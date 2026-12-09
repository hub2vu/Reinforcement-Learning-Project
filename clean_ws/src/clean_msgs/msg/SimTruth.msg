# What only the simulator knows about the car and the scene (clean_sim sim_truth, from Unity's SimGroundTruth.cs).
# SIMULATION ONLY: for the teacher that makes training data and for checking a drive. A real car has no such topic,
# so nothing that is meant to drive the real car may subscribe to it.
#
# Frame "sim_map": X = Unity x, Y = Unity z [m], seen from above, angles counter-clockwise from +X.

std_msgs/Header header      # stamp = when the sample arrived, frame_id = "sim_map"
float32 sim_time            # Unity's clock at the sample [s]

float32 x                   # middle of the rear axle
float32 y
float32 yaw                 # heading [rad]
float32 speed               # along the heading, backwards negative [m/s]
float32 yaw_rate            # left turn positive [rad/s]
float32 steering_deg        # wheel angle Unity has applied, left positive

uint32 collisions           # how often the car body has touched something solid since Play
bool red_light              # the traffic light shows red

float32[] car_x             # the other moving cars that are switched on: middle of each
float32[] car_y
float32[] car_yaw
