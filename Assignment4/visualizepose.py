# want to visualize the pose estimation results
import numpy as np
import matplotlib.pyplot as plt
import json



def visualize_pose(filepath):
    # this code will take a json file containing pose estimation results
    # the json has two differents object types:
    # {"ts": 1777748572.2210155, "iso": "2026-05-02T19:02:52.221Z", "key": "tb/slam/pose", "payload": {"frame": 0, "pose": [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0]}}
    # {"ts": 1777748572.4779172, "iso": "2026-05-02T19:02:52.477Z", "key": "tb/slam/status", "payload": {"status": "tracking", "frame_count": 2, "timestamp": 1777748572.1756442}}
    # so we want to filter for key == "tb/slam/pose" and then extract the pose data
    with open(filepath, "r") as f:
        data = [json.loads(line) for line in f]
    poses = [entry["payload"]["pose"] for entry in data if entry["key"] == "tb/slam/pose"]
    # now we have a list of poses, each pose is a 12 element list representing a 3x4 transformation matrix
    # we want to visualize the trajectory of the camera, so we will extract the translation components (the last column of the matrix) and plot them
    translations = np.array([pose[3::4] for pose in poses])  # extract the translation components, which are every 4th element starting from index 3
    # plt.figure()
    plt.ylim(-0.2, 0.2)
    plt.plot(translations[:, 0], translations[:, 2], label="Camera Trajectory")
    plt.xlabel("X")
    plt.ylabel("Y")
    # make the y axis range smaller to better visualize the trajectory
    plt.title("Camera Trajectory from Pose Estimation")
    plt.legend()
    plt.axis("equal")
    plt.grid()
    # plt.show()
    # plt.savefig("camera_trajectory.png")


    # also do a 3d scatterplot of the translations colored by index
    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    scatter = ax.scatter(translations[:, 0], translations[:, 1], translations[:, 2], c=np.arange(len(translations)), cmap="viridis")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title("Camera Trajectory in 3D")
    fig.colorbar(scatter, label="Frame Index")
    plt.savefig("camera_trajectory_3d.png")
    # plt.show()

if __name__ == "__main__":
    visualize_pose("../data/slam/trackedposes.jsonl")