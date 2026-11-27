#!/usr/bin/env python3

import random
import numpy
import qpsolvers
import rclpy
from rclpy.node import Node
from std_msgs.msg import Header
from sensor_msgs.msg import JointState
from geometry_msgs.msg import TransformStamped, Transform, Vector3
from visualization_msgs.msg import Marker, MarkerArray
import tf_transformations as tf
from interactive_markers.interactive_marker_server import InteractiveMarkerServer
from robot_model import RobotModel, Joint
from robot_model import hat as skew
from markers import addMarker, processFeedback, iPoseMarker, frame, point, quaternion, colorRGBA

class Controller(object):
    damping = 0.1
    threshold = 0.1

    def __init__(
        self,
        node,
        solver="qp",
        pose=TransformStamped(
            header=Header(frame_id="panda_link8"),
            child_frame_id="target",
            transform=Transform(
                rotation=quaternion(*tf.quaternion_about_axis(numpy.pi / 4, [0, 0, 1])),
                translation=Vector3(x=0.0, y=0.0, z=0.105),
            ),
        ),
    ):

        self.node = node
        self.solve = self.solve_pinv if solver == "pinv" else self.solve_qp
        self.robot = RobotModel(node)
        self.robot._add(Joint(pose))  # add a fixed end-effector transform
        self.joint_pub = self.node.create_publisher(JointState, "/target_joint_states", 10)
        self.joint_msg = JointState()
        self.joint_msg.name = [j.name for j in self.robot.active_joints]
        self.reset()
        self.target_link = pose.child_frame_id
        self.T, self.J = self.robot.fk(self.target_link, dict(zip(self.joint_msg.name, self.joint_msg.position)))
        self.N = self.J.shape[1]  # number of (active) joints
        self.preferred_joints = numpy.copy(self.joint_msg.position)
        self.joint_weights = numpy.ones(self.N)
        self.cartesian_weights = numpy.ones(6)
        self.mins = numpy.array([j.min for j in self.robot.active_joints])
        self.maxs = numpy.array([j.max for j in self.robot.active_joints])
        self.prismatic = numpy.array([j.jtype == j.prismatic for j in self.robot.active_joints])

        # prepare publishing eef trace
        self.trace_marker = Marker(type=Marker.LINE_STRIP, header=Header(frame_id='world'),
                                   ns='trace', color=colorRGBA(0, 1, 1, 0.5))
        self.trace_marker.pose.orientation.w = 1.
        self.trace_marker.scale.x = 0.01  # line width
        self.marker_pub = self.node.create_publisher(MarkerArray, '/marker_array', 10)

        self.targets = dict()

    def setTarget(self, name, goal):
        self.targets[name] = goal

    def reset(self):
        self.joint_msg.position = [
            (j.min + j.max) / 2 + 0.1 * (j.max - j.min) * random.uniform(0, 1)
            for j in self.robot.active_joints
        ]

    def actuate(self, q_delta):
        """Move robot by given changes to joint angles"""
        # convert self.joint_msg.position to numpy array and add q_delta
        q = numpy.asarray(self.joint_msg.position) + q_delta.ravel()
        # clip (prismatic) joints
        q[self.prismatic] = numpy.clip(q[self.prismatic], self.mins[self.prismatic], self.maxs[self.prismatic])
        self.joint_msg.position = q  # write back q into joint message (which converts to array.array)
        self.joint_pub.publish(self.joint_msg)  # publish new joint state
        joints = dict(zip(self.joint_msg.name, self.joint_msg.position))  # turn list of names and joint values into map
        self.T, self.J = self.robot.fk(self.target_link, joints)  # compute new forward kinematics and Jacobian

        # publish eef marker
        msg = MarkerArray(markers=frame(self.T, scale=0.05, ns='eef frame'))
        trace = self.trace_marker.points
        trace.append(point(*self.T[0:3, 3]))
        if (len(trace) > 1000):
            del trace[0]
        msg.markers.append(self.trace_marker)
        self.marker_pub.publish(msg)

    def solve_pinv(self, tasks):
        """Hierarchically solve tasks of the form J dq = e"""
        def invert_clip(s):
            return 1./s if s > self.threshold else 0.

        def invert_damp(s):
            return s / (s**2 + self.damping**2)

        def invert_smooth_clip(s):
            return 1./s if s > self.threshold else s / (self.threshold**2)

        def invert_smooth_damped(s):
            return 1./s if s > self.threshold else s / (s**2 + (s - self.threshold)**2)

        N = numpy.identity(self.N)  # nullspace projector of previous tasks
        JA = numpy.zeros((0, self.N))  # accumulated Jacobians
        qdot = numpy.zeros(self.N)

        if isinstance(tasks, tuple):
            tasks = [tasks]

        for task in tasks:
            try:
                J, e = task
            except ValueError:
                # formulate inequality task as equality task via clipping
                J, ub, lb = task
                e = (lb + ub) / 2.0
                tol = (ub - lb) / 2.0
                e = e - numpy.clip(e, -tol, tol)
                J = J.copy()  # modify a copy only
                disabled = numpy.absolute(e) < 1e-6
                J[disabled] = 0.0

            U, S, Vt = numpy.linalg.svd(J.dot(N) * self.joint_weights[None, :])
            # compute V'.T = V.T * Mq.T
            Vt *= self.joint_weights[None, :]

            rank = min(U.shape[0], Vt.shape[1])
            for i in range(rank):
                S[i] = invert_smooth_clip(S[i])

            qdot += numpy.dot(Vt.T[:, 0:rank], S * U.T.dot(numpy.array(e) - J.dot(qdot))).reshape(qdot.shape)

            # compute new nullspace projector
            JA = numpy.vstack([JA, J])
            U, S, Vt = numpy.linalg.svd(JA)
            accepted_singular_values = (S > 1e-3).sum()
            VN = Vt[accepted_singular_values:].T
            N = VN.dot(VN.T)
        self.nullspace = VN  # remember nullspace basis
        return qdot

    def solve_qp(self, tasks):
        """Solve tasks (J, ub, lb) of the form lb ≤ J dq ≤ ub
        using quadratic optimization: https://pypi.org/project/qpsolvers
        and considering task priorities.
        Thus, incrementally build more complex QP problems by adding tasks one by one.
        Both, equality and inequality constraints are handled as soft constraints via slack variables.
        """

        maxM = numpy.amax([task[0].shape[0] for task in tasks]) # max task dimension
        sumM = numpy.sum([task[0].shape[0] for task in tasks]) # sum of all task dimensions
        usedM = 0  # number of used task rows in G, h
        # allocate arrays once and fill/use them incrementally below
        G, h = numpy.zeros((2*sumM, self.N + maxM)), numpy.zeros(2*sumM)
        P = numpy.identity(self.N+maxM)
        P[self.N:, self.N:] *= 1.0  # use different scaling for slack variables?
        q = numpy.zeros(self.N + maxM)

        # joint velocity bounds + slack bounds
        upper = numpy.hstack([numpy.minimum(0.1, self.maxs - self.joint_msg.position), numpy.zeros(maxM)])
        lower = numpy.hstack([numpy.maximum(-0.1, self.mins - self.joint_msg.position), numpy.full(maxM, -numpy.inf)])

        # initialize solution
        dq = numpy.zeros(self.N)

        def add_constraint(A, bound):
            G[usedM:usedM+M, :N] = A
            G[usedM:usedM+M, N:N+M] = numpy.identity(M)  # allow (negative) slack variables
            h[usedM:usedM+M] = bound
            return usedM + M

        for idx, task in enumerate(tasks):  # iterate over all tasks
            try:  # inequality tasks are pairs of (J, ub, lb=None)
                J, ub, lb = task
            except ValueError:  # equality tasks are pairs of (J, err)
                J, ub = task
                lb = ub  # turn into inequality task: err ≤ J dq ≤ err
            J = numpy.atleast_2d(J)
            M, N = J.shape

            # augment G, h with current task's constraints
            oldM = usedM
            usedM = add_constraint(J, ub)  # add new task's upper bound constraint
            if lb is not None:  # add new task's lower bound constraint (if present)
                usedM = add_constraint(-J, -lb)

            result = qpsolvers.solve_qp(P=P[:N+M, :N+M], q=q[:N+M],
                                        G=G[:usedM, :N+M], h=h[:usedM], A=None, b=None,
                                        lb=lower[:N+M], ub=upper[:N+M],
                                        solver='osqp')
            if result is None:
                usedM = oldM  # ignore subtask and continue with subsequent tasks
            else:  # adapt current task's constraints for next iteration
                # split solution into joint velocities and slack variables
                dq, slacks = result[:N], result[N:]
                # next task's slack variables don't affect this one anymore
                G[oldM:usedM,N:N+M] = 0
                # adapt their upper/lower bounds with found slack variables w_i^*
                h[oldM:oldM+M] += slacks
                if oldM+M < usedM:
                    h[oldM + M : usedM] -= slacks
        self.nullspace = numpy.zeros((self.N, 0))
        return dq

    @staticmethod
    def vstack(items):
        return numpy.vstack(items) if items else None

    @staticmethod
    def hstack(items):
        return numpy.hstack(items) if items else None

    @staticmethod
    def stack(tasks):
        """Combine all tasks by stacking them into a single Jacobian"""
        Js, errs = zip(*tasks)
        return numpy.vstack(Js), numpy.hstack(errs)

    def position_task(self, T_tgt, T_cur, scale=1.0):
        """Move eef towards a specific target point in base frame"""
        return self.J[:3], scale*(T_tgt[0:3, 3]-T_cur[0:3, 3])

    def orientation_task(self, T_tgt, T_cur, scale=1.0):
        """Move eef into a specific target orientation in base frame"""
        delta = numpy.identity(4)
        delta[0:3, 0:3] = T_cur[0:3, 0:3].T.dot(T_tgt[0:3, 0:3])
        angle, axis, _ = tf.rotation_from_matrix(delta)
        # transform rotational velocity from end-effector into base frame orientation (only R!)
        return self.J[3:], scale*(T_cur[0:3, 0:3].dot(angle * axis))

    def pose_task(self, T_tgt, T_cur, scale=(1.0, 1.0)):
        """Perform position and orientation task with same priority"""
        return self.stack([self.position_task(T_tgt, T_cur, scale=scale[0]),
                           self.orientation_task(T_tgt, T_cur, scale=scale[1])])

    def joint_task(self, scale=0.1):
        """Move towards a set of preferred joints, consumes all DOFs"""
        qerr = self.joint_msg.position - self.preferred_joints
        J = numpy.identity(self.J.shape[1])
        return J, -scale*qerr

    def distance_task(self, T_tgt, T_cur, dist=0, scale=1.0):
        """Keep distance to target position, not considering (approach) direction"""
        delta = T_cur[0:3, 3] - T_tgt[0:3, 3]
        return delta.T.dot(self.J[:3]), -scale * (numpy.linalg.norm(delta) - dist)

    def plane_task(self, normal, dist, scale=1.0):
        """Move eef within plane given by normal vector and distance to origin"""
        return normal.T.dot(self.J[:3]), -scale * (normal.dot(self.T[0:3, 3]) - dist)

    def parallel_axes_task(self, axis, reference, scale=1.0):
        """Align axis in eef frame to be parallel to reference axis in base frame"""
        axis = self.T[0:3, 0:3].dot(axis)  # transform axis from eef frame to base frame
        return (skew(reference).dot(skew(axis))).dot(self.J[3:]), scale * numpy.cross(reference, axis)

    def cone_task(self, axis, reference, threshold):
        """Align axis in eef frame to lie in cone spanned by reference axis and opening angle acos(threshold)"""
        axis = self.T[0:3, 0:3].dot(axis)  # transform axis from eef frame to base frame
        return reference.T.dot(skew(axis)).dot(self.J[3:]), (reference.T.dot(axis) - threshold), None

    def position_control(self, target):
        q_delta = self.solve(self.position_task(target, self.T))
        self.actuate(q_delta)

    def pose_control(self, target):
        q_delta = self.solve(self.pose_task(target, self.T))
        self.actuate(q_delta)

    def hierarchic_control(self, target):
        # position control > orientation control > joints
        q_delta = self.solve([self.position_task(target, self.T),
                              self.orientation_task(target, self.T),
                              self.joint_task()])
        # pose > joints
        # q_delta = self.solve([self.pose_task(target, self.T), self.joint_task()])
        self.actuate(q_delta)


if __name__ == '__main__':
    rclpy.init()
    node = Node("ik")

    try:
        c = Controller(node)

        ims = InteractiveMarkerServer(node, "controller")
        addMarker(ims, iPoseMarker(c.T), processFeedback(c.setTarget))
        ims.applyChanges()

        timer = node.create_timer(0.02, lambda: c.hierarchic_control(c.targets["pose"]))
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    else:
        node.destroy_node()
        rclpy.shutdown()
