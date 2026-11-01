#!/usr/bin/env python3

import sys
import threading
import signal
import numpy
import rclpy
from argparse import ArgumentParser
from controller import Controller, tf
from markers import iMarker, iPositionMarker, iPoseMarker, iPlaneMarker, iConeMarker, addMarker, processFeedback, sphere, box, plane, vector
from interactive_markers.interactive_marker_server import InteractiveMarkerServer

from python_qt_binding.QtCore import Qt, QTimer
from python_qt_binding.QtGui import QFontDatabase
from python_qt_binding.QtWidgets import QApplication, QWidget, QSlider, QLabel, QVBoxLayout


class Slider(QSlider):
    """QSlider variant that jumps back to zero when released"""

    def __init__(self):
        super(Slider, self).__init__(Qt.Orientation.Horizontal)
        self.setRange(-1000, 1000)
        self.setValue(0)
        self.sliderReleased.connect(lambda: self.setValue(0))


class Gui(QWidget):

    def __init__(self, controller, modes):
        super(Gui, self).__init__()
        self.controller = controller
        self.modes = modes
        self.errors = QLabel()
        self.errors.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.sliders = []

        layout = QVBoxLayout()
        layout.addWidget(QLabel('errors:'))
        layout.addWidget(self.errors)
        layout.addWidget(QLabel('nullspace control:'))
        for _ in range(controller.N):
            slider = Slider()
            self.sliders.append(slider)
            layout.addWidget(slider)
        self.setLayout(layout)

    def onValueChanged(self, index, value):
        self.ns[index] = value

    def showErrors(self, tasks):
        numpy.set_printoptions(precision=3, suppress=True)
        self.errors.setText("\n".join([str(t[1]) for t in tasks]))

    def loop(self):
        c = self.controller
        ims = InteractiveMarkerServer(c.node, "controller")
        rate = c.node.create_rate(50)

        modes = self.modes

        # always show a sphere marker (larger one if distance mode is on)
        markers = [sphere(radius=0.1 if "dist" in modes else 0.01)]

        if "pose" in modes:  # pose marker
            addMarker(ims, iPoseMarker(c.T, markers=markers, name="main"),
                      processFeedback(c.setTarget))
        elif "plane" in modes:  # plane marker
            markers.append(plane())
            addMarker(ims, iPlaneMarker(c.T[0:3, 3], markers=markers, name="main"),
                      processFeedback(c.setTarget))
        elif "box" in modes:  # constrain position to box
            tol = 0.5 * numpy.array([0.2, 0.1, 0.05])  # tolerance box
            markers.append(box(size=vector(*(2.0 * tol))))
            addMarker(ims, iPositionMarker(c.T[0:3, 3], markers=markers, name="main"),
                      processFeedback(c.setTarget))
        else:  # simple sphere marker as fallback
            addMarker(ims, iMarker(c.T, markers=markers, name="main"),
                      processFeedback(c.setTarget))

        if "cone" in modes:  # constrain orientation to cone
            eef_axis = numpy.array([0, 1, 0])  # y-axis to align with cone axis
            T = c.T
            T[0:3, 3] = numpy.array([-0.25, 0, 0])  # place cone next to the robot
            # add cone marker aligned with current eef's y-axis
            cm = iConeMarker(ims, T.dot(tf.rotation_matrix(numpy.pi/2, [-1, 0, 0])),
                             pose_cb=c.setTarget, angle_cb=c.setTarget)
        ims.applyChanges()

        ns_old = numpy.zeros((c.N, 0))
        while rclpy.ok():
            # Setup task stack using current marker target
            T = c.targets["main"]
            # By default, align gripper to world's z-axis
            normal = numpy.array([0, 0, 1])

            # First handle mutually exclusive modes
            if "pose" in modes:  # position + orientation control
                tasks = [c.pose_task(T, c.T)]

            elif "plane" in modes:
                # move on a plane spanned by xy axes of marker
                normal = T[0:3, 2]  # align gripper to plane's z-axis
                tasks = [c.plane_task(normal, normal.dot(T[0:3, 3]), scale=0.1)]

            elif "box" in modes:  # constrain position
                J, e = c.position_task(T, c.T)
                lb_violated, ub_violated = (e < -tol), (e > tol)
                violated = lb_violated | ub_violated
                # clip errors to box boundaries
                clipped = numpy.array(e, copy=True)
                clipped[lb_violated] -= -tol[lb_violated]
                clipped[ub_violated] -= tol[ub_violated]
                # if error violates box constraint, move into box via equality task and clipped error
                tasks = [(J[violated], clipped[violated])]

            else:
                tasks = []

            # Next, add optional tasks in the order of specification on the cmdline
            for m in modes:
                if m == "dist":  # maintain distance 0.1 to center
                    tasks.append(c.distance_task(T, c.T, dist=0.1, scale=0.1))

                elif m == "rotate":  # rotate with constant speed about normal axis
                    tasks.append((normal.T.dot(c.J[3:]), 0.01))
                elif m == "rotateCenter":
                    # rotate about center with linear velocity: w x r
                    r = T[0:3, 3] - c.T[0:3, 3]
                    tasks.append((c.J[:3], numpy.cross(0.1 * normal, r)))

                elif m == "parallel":  # using parallel_axes_task
                    tasks.append(c.parallel_axes_task(numpy.array([0, 1, 0]), normal))
                elif m == "cone":  # using cone_task
                    tasks.append(c.cone_task(numpy.array([0, 1, 0]), normal, threshold=1.0))

            self.showErrors(tasks)
            q_delta = c.solve(tasks)

            # nullspace control
            N = c.nullspace.shape[1]  # dimensionality of nullspace
            ns = numpy.array([s.value() for s in self.sliders[:N]])  # slider values
            # disable inactive nullspace sliders
            for i, s in enumerate(self.sliders):
                s.setEnabled(i < N)
            # align new nullspace basis to previous one (vectors might be flipped)
            N = min(N, ns_old.shape[1])  # minimum number of columns before and now
            c.nullspace[:, :N] *= numpy.sign(numpy.sum(c.nullspace[:, :N] * ns_old[:, :N], axis=0))
            ns_old = c.nullspace
            # apply nullspace motion
            q_delta += c.nullspace.dot(1e-4 * ns)

            c.actuate(q_delta)
            try:
                rate.sleep()
            except rclpy.exceptions.ROSInterruptException:
                break


parser = ArgumentParser()
parser.add_argument(
    "modes",
    type=str,
    nargs="+",
    default="pose",
    help="control mode",
    choices=[
        "pose",
        "plane",
        "box",
        "dist",
        "rotate",
        "rotateCenter",
        "parallel",
        "cone",
    ],
)
args = parser.parse_args()

rclpy.init()
node = rclpy.node.Node("ik")

app = QApplication(sys.argv)
app.setApplicationDisplayName("Constrained-based Control Demo")
gui = Gui(Controller(node), args.modes)
gui.show()

executor = rclpy.executors.SingleThreadedExecutor()
executor.add_node(node)
executor_thread = threading.Thread(target=executor.spin, daemon=True)
executor_thread.start()

threading.Thread(target=gui.loop).start()

# Setup signal handler for Ctrl-C to gracefully quit the application
signal.signal(signal.SIGINT, lambda sig, frame: app.quit())
# Start a timer to periodically handover execution to Python
timer = QTimer()
timer.start(200)
timer.timeout.connect(lambda: None)

# Run Qt's event loop (in C++)
app.exec()

executor.shutdown()
executor_thread.join()

node.destroy_node()
rclpy.shutdown()
