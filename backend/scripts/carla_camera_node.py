"""ROS2 node: spawns a CARLA car + RGB camera and publishes /camera/image_raw.

Start CARLA first (./CarlaUE4.sh). Requires ROS2 Humble + `pip install carla==0.9.15`.
"""
import carla
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image


class CarlaCam(Node):
    def __init__(self):
        super().__init__("carla_camera")
        self.pub = self.create_publisher(Image, "/camera/image_raw", 10)

        client = carla.Client("localhost", 2000)
        client.set_timeout(10.0)
        world = client.get_world()
        library = world.get_blueprint_library()

        self.car = world.spawn_actor(
            library.filter("vehicle.tesla.model3")[0], world.get_map().get_spawn_points()[0]
        )
        self.car.set_autopilot(True)

        cam_bp = library.find("sensor.camera.rgb")
        cam_bp.set_attribute("image_size_x", "1280")
        cam_bp.set_attribute("image_size_y", "720")
        self.camera = world.spawn_actor(
            cam_bp, carla.Transform(carla.Location(x=1.5, z=1.6)), attach_to=self.car
        )
        self.camera.listen(self.on_img)

    def on_img(self, im):
        msg = Image()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "camera"
        msg.height, msg.width, msg.encoding = im.height, im.width, "bgra8"
        msg.step = im.width * 4
        msg.data = bytes(im.raw_data)
        self.pub.publish(msg)

    def cleanup(self):
        self.camera.stop()
        self.camera.destroy()
        self.car.destroy()


def main():
    rclpy.init()
    node = CarlaCam()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.cleanup()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
