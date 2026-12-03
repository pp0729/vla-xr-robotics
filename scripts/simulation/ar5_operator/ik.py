"""One independent full-flange Placo solver per V2 arm."""
import numpy as np
import placo

from .frames import pose_error


class ArmIK:
    def __init__(self, scene, side):
        self.scene=scene
        self.side=side
        self.slice=slice(0,7) if side=='left' else slice(7,14)
        self.robot=placo.RobotWrapper(str(scene.urdf_path))
        self.solver=placo.KinematicsSolver(self.robot)
        self.solver.dt=scene.control_dt
        self.solver.mask_fbase(True)
        self.solver.enable_joint_limits(True)
        # One final velocity/acceleration governor acts on MuJoCo ctrl.
        # A single Placo solve must be able to reach the whole pose to
        # distinguish reachability from an ordinary rate-limited lag.
        self.solver.enable_velocity_limits(False)
        self.offsets=[self.robot.get_joint_offset(name) for name in scene.joint_names]
        if len(set(self.offsets))!=14:
            raise ValueError('Placo V2 joint offsets overlap')
        robot_joints=list(self.robot.joint_names())
        if not set(scene.joint_names).issubset(robot_joints):
            raise ValueError('Placo and MuJoCo V2 arm joint names differ')
        # The simplified OmniPicker joints may be present in the URDF, but
        # must never be available to a seven-axis arm TCP solve.
        for name in robot_joints:
            if name not in scene.joint_names:
                self.solver.mask_dof(name)
        for i,name in enumerate(scene.joint_names):
            if not np.allclose(self.robot.get_joint_limits(name),scene.bounds[i]):
                raise ValueError('Placo and vendor joint limits differ')
            # Placo 0.10.2 exposes RobotWrapper.set_joint_limits. Keep the
            # vendor limits in the URDF/MJCF; only this solver uses the
            # narrower, configured simulation working interval.
            self.robot.set_joint_limits(name,float(scene.lower[i]),float(scene.upper[i]))
            if not np.allclose(self.robot.get_joint_limits(name),
                               [scene.lower[i],scene.upper[i]]):
                raise ValueError('Placo working joint interval was not applied: '+name)
            if i in range(self.slice.start,self.slice.stop):
                self.solver.unmask_dof(name)
            else:
                self.solver.mask_dof(name)
        self.flange=scene.flange_names[side]
        self.set_seed(scene.initial)
        self.task=self.solver.add_frame_task(self.flange,self.robot.get_T_world_frame(self.flange))
        self.task.configure(side+'_full_flange','soft',1.0)
        self.posture_task=self.solver.add_joints_task()
        self.set_posture_reference(scene.initial)
        self.posture_task.configure(side+'_weak_elbow_posture','soft',float(scene.config['ik_posture_weight']))
        self.last_good=scene.initial[self.slice].copy()

    def set_posture_reference(self, full_q):
        """Set the reference for the existing weak joint task, independently of solver seed."""
        self.posture_task.set_joints({name:float(full_q[i])
                                      for i,name in enumerate(self.scene.joint_names)})

    def set_seed(self, full_q):
        q=self.robot.state.q.copy()
        for i,offset in enumerate(self.offsets):
            q[offset]=float(full_q[i])
        self.robot.state.q=q
        self.robot.update_kinematics()

    def solve(self,target,seed_full):
        self.set_seed(seed_full)
        self.task.T_world_frame=target
        error=None
        iterations=0
        try:
            for iterations in range(1,int(self.scene.config['ik_max_iterations'])+1):
                self.solver.solve(True)
                self.robot.update_kinematics()
                pose=self.robot.get_T_world_frame(self.flange)
                error=pose_error(pose,target)
                if error[0]<=self.scene.config['ik_position_tolerance_m'] and error[1]<=self.scene.config['ik_rotation_tolerance_rad']:
                    break
        except (RuntimeError,ValueError,FloatingPointError) as exc:
            return None,{'status':'solver_error','side':self.side,
                         'reason':str(exc),'iterations':iterations}
        candidate=np.asarray([self.robot.state.q[o] for o in self.offsets],dtype=float)
        if not np.isfinite(candidate).all():
            return None,{'status':'nonfinite','side':self.side,'iterations':iterations}
        result=seed_full.copy()
        result[self.slice]=candidate[self.slice]
        reached=(error is not None and
            error[0]<=self.scene.config['ik_position_tolerance_m'] and
            error[1]<=self.scene.config['ik_rotation_tolerance_rad'])
        in_work=bool(np.all(result[self.slice]>=self.scene.lower[self.slice]-1e-9) and
                     np.all(result[self.slice]<=self.scene.upper[self.slice]+1e-9))
        local_margin=np.minimum(result[self.slice]-self.scene.lower[self.slice],
                                self.scene.upper[self.slice]-result[self.slice])
        closest=int(np.argmin(local_margin))
        joint=self.scene.joint_names[self.slice.start+closest]
        # A pose that meets the flange tolerances is accepted even when the
        # redundant joint solution sits near the working interval boundary.
        if reached and in_work:
            status='solved'
        elif not in_work or local_margin[closest]<.01:
            status='work_joint_limit'
        else:
            status='ik_not_converged'
        return (result if status=='solved' else None),{'status':status,'side':self.side,
            'position_error_m':error[0] if error else None,
            'rotation_error_rad':error[1] if error else None,
            'iterations':iterations,
            'closest_joint':joint,'closest_work_margin_rad':float(local_margin[closest])}

    def reset(self):
        self.last_good=self.scene.initial[self.slice].copy()
        self.set_seed(self.scene.initial)
        self.task.T_world_frame=self.robot.get_T_world_frame(self.flange)
