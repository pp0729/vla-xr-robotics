"""Prepare the native LeRobot batch on the capture workstation and optionally fine-tune N1.5."""
import argparse
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZipFile


RAW = Path.home() / "projects/XRoboToolkit-Teleop-Sample-Python/logs/ar5_capture_episodes"
OUTPUT = Path.home() / "projects/vla-robotics-pipeline/local-data/AR5_left_native_pickplace_20261203"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def dump(path, value):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
        temp = Path(stream.name)
    temp.replace(path)


def load_inputs(pkg, directory):
    with ZipFile(pkg) as z:
        for label in z.namelist():
            rel = Path(label)
            if rel.is_absolute() or ".." in rel.parts:
                raise ValueError("程序包路径无效")
            dest = directory / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            with z.open(label) as src, dest.open("wb") as out:
                shutil.copyfileobj(src, out)
    frozen = json.loads(gzip.decompress((directory/"labels.json.gz").read_bytes()))
    sources = {}
    for line in (directory/"batch_files.sha256").read_text().splitlines():
        sha, name = line.split(maxsplit=1)
        sources[name.strip()] = sha
    return frozen, sources


def check_sources(raw, records, sources):
    included = {r["episode"] for r in records}
    for rel, sha in sources.items():
        name, file = rel.split("/", 1)
        if name not in included:
            continue
        path = (raw / rel).resolve()
        if raw not in path.parents or not path.is_file():
            raise FileNotFoundError(f"缺少原始文件：{path}")
        if path.suffix.lower() != ".avi" and digest(path) != sha:
            raise ValueError(f"原始记录内容与质检时不同：{path}")
    for record in records:
        name = record["episode"]
        prefix = name + "/"
        videos = {k[len(prefix):]: val for k,val in sources.items()
                  if k.startswith(prefix) and k.endswith(".avi")}
        if len(videos) != 3:
            raise ValueError(f"本批校验清单中未找到三个原始视频：{name}")
        record["source_video_sha256"] = videos


def main():
    p = argparse.ArgumentParser(description="把左臂真机完整抓放转为标准 GR00T N1.5 数据。")
    p.add_argument("--raw", type=Path, default=RAW)
    p.add_argument("--out", type=Path, default=OUTPUT)
    p.add_argument("--repo", type=Path, help="已有的 Isaac-GR00T N1.5 源码根目录")
    opts = p.add_mutually_exclusive_group()
    opts.add_argument("--train", action="store_true", help="官方数据检查通过后，立即用本机 GPU 执行第一轮训练")
    opts.add_argument("--data-only", action="store_true", help="只导出数据，便于在另一台机器训练")
    p.add_argument("--model", type=Path, help="已下载的 GR00T-N1.5-3B 权重目录")
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--checkpoint-output", type=Path)
    args = p.parse_args()
    raw, out = (x.expanduser().resolve() for x in (args.raw, args.out))
    if raw == out or raw in out.parents or out in raw.parents:
        raise ValueError("输出目录与原始数据目录必须分开。")
    with tempfile.TemporaryDirectory(prefix="ar5-native-") as temp:
        files = Path(temp)
        frozen, sources = load_inputs(Path(sys.argv[0]), files)
        records = frozen
        if len(records) != 28 or sum(len(ep["rows"]) for ep in records) != 10539:
            raise ValueError("内置标签不是本批已核对的 28 条示范。")
        sys.path.insert(0, str(files))
        from export_native import export
        from train_native import repository, run
        out.parent.mkdir(parents=True, exist_ok=True)
        ident = digest(files/"labels.json.gz")
        watch = out / "provenance/native_release.json"
        with (out.parent/("." + out.name + ".lock")).open("a") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            if out.exists():
                if not watch.is_file() or json.loads(watch.read_text()).get("labels_sha256") != ident:
                    raise ValueError(f"已有同名目录。请选择新的 --out：{out}")
                print(f"本批数据已经导出：{out}，继续读取检查。", flush=True)
            else:
                check_sources(raw, records, sources)
                print(f"开始生成 {len(records)} 条完整抓放，每条保留左臂移动、夹紧和放开的顺序。", flush=True)
                with tempfile.TemporaryDirectory(dir=out.parent, prefix=".ar5-native-") as td:
                    stage = Path(td)/"dataset"
                    receipt = export(records, raw, stage)
                    expected = sum(len(r["rows"]) for r in records)
                    if receipt["episodes"] != len(records) or receipt["frames"] != expected:
                        raise ValueError("输出的示范数或训练行数与原始记录不符。")
                    shutil.copytree(files/"training", stage/"training")
                    for name in ("train_native.py", "README.md"):
                        shutil.copyfile(files/name, stage/name)
                    pdir = stage/"provenance"
                    for name in ("review.csv", "batch_files.sha256", "reconstruct_delta.py", "source_qa.json", "labels.json.gz", "timeline_input.zip"):
                        shutil.copyfile(files/name, pdir/name)
                    dump(pdir/"native_release.json", {"labels_sha256":ident, "episodes":len(records),
                                                     "frames":expected, "action_dim":7, "observation":"3 RGB + task"})
                    if out.exists():
                        raise FileExistsError(out)
                    stage.rename(out)
            print(f"数据集：{out}", flush=True)
            if args.data_only:
                return
            repo = repository(args.repo)
            env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                       NO_ALBUMENTATIONS_UPDATE="1", PYTHONDONTWRITEBYTECODE="1")
            report = out/"provenance/native_loader_check.json"
            subprocess.run([sys.executable,"-B",str(out/"training/check_native.py"),
                            "--dataset",str(out),"--repo",str(repo),"--report",str(report)],
                           env=env, check=True)
            print(f"GR00T N1.5 官方读取检查通过。回执：{report}",flush=True)
            if args.train:
                run(out, repo, args.model, args.steps, args.batch_size, args.checkpoint_output)


if __name__ == "__main__":
    try:
        main()
    except (ImportError, ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        sys.exit(f"未完成：{exc}")
