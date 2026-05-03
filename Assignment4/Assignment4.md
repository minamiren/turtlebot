# Visual SLAM

## Code locations:
- /data/slam/slam.jsonl and /data/slam/trackedposes.jsonl <-> Tracked poses for Task 3
- /slam <-> All VSLAM implementation code
- All other code within Assignment4/ folder

# Task 1 - VO Implementation
The code for visual odometry can be found at visualodometry.py. This code is a re-implementation of the C++ code provided by the lecture series in the assignment. This visual odometry implementation is monocular, using a single camera. The implementation works as follows:

1. First, it reads in the starting frames.
2. Then, it detects features in the first frame using feature detection and tracks them to the second frame, dropping any undetected features in the second frame.
3. Next is when the essential matrix and is estimated and the pose is recovered; aka finding R and t.
4. Then the remaining frames are iterated through, where new features are tracked every 20 frames, or when too few features have been detected, and a new pose estimate is detected and a trajectory is established.
5. Finally, I visualize the trajectory on top of the ground truth of the video.

Due to some error, after the first turn that the car makes for visual odometry, new poses are no longer estimated (R and t constantly just return inversed versions of each other, so the pose does not change). I could not figure out the reason for this, but assumed it had to do with a math or zeroing error. Otherwise, I can show the trajectories here:

![image](task1pose.jpg)

As you can see, the red assumed pose goes until the first turn (the green is partially on top of the tracked poses at first), and then the tracked pose fails to continue to update. The ground truth continues to run. Google tells me that this can be a problem with how features are tracked, and I worry that it stems from not being able to track features between frames during the turn sufficiently, and therefore the pose is no longer being updated because all of the features are no longer tracked. 

# Task 2 - VSLAM on video

The project assignment was altered to be purely showing the functionality of the demo video. In order to run the demo, these were the commands that I used inside the cloned stella_vslam repository:

```
xhost +local:

docker run -it --rm --privileged -e DISPLAY=$DISPLAY -v /tmp/.X11-unix/:/tmp/.X11-unix:ro -v /home/ren/workspaces/turtlebot3_ws/src/new-maze/turtlebot-maze/Assignment4/aist_living_lab_1/:/stella_vslam_examples/build/aist_living_lab_1 stella_vslam-iridescence

curl -sL "https://github.com/stella-cv/FBoW_orb_vocab/raw/main/orb_vocab.fbow" -o orb_vocab.fbow

./run_video_slam -v ./orb_vocab.fbow -m ./aist_living_lab_1/video.mp4 -c ../../../stella_vslam/example/aist/equirectangular.yaml --frame-skip 3 --no-sleep --map-db-out map.msg 
```

The video of VSLAM being ran and my quick demo overview of how it works [can be found here.](https://youtu.be/KQuH74Neh9k)

# Task 3 - VSLAM Integration

The final task is for integration with VSLAM for the enhanced house in the turtlebot simulation. The slam code was provided to us and uses the image provided by the turtlebot images published by ros and the simulated camera config and publishes pose estimates to tb/slam/pose over Zenoh; the slam-logger reads in these poses, which can then be used to visualize the estimated pose trajectory. I drove the robot around the house for a while and then implemented a few visualizations.

I obtained these visualizations using the visualizepose.py file, which reads in the data found in /data/slam/trackedposes.jsonl and filters for just the pose data, reading in the XYZ data without the rotation matrix.

![image](camera_trajectory.png)

This is speculation on my part, but I believe that because a lot of what is required by the house geometry is turning around and retracing steps, it was more difficult to 'close a circuit,' as circuits weren't really created. However, we can still see the clear general shape of the house, as I travelled up to the upper right hand corner, then down to the lower right, lower left, and back to the upper left hand corner and then back down. I think that although the pose estimation isn't perfect, it is clearly doing an admirable job of estimating where the robot is. 

![image](camera_trajectory_3d.png)

This is a three-dimensional plot where I colour the data points by time (darker data points made in earlier frames and lighter data points in later frames). However, it is a bit difficult to see the path here due to the Z data making visualization difficult, so I reoriented the graph a little bit as in the next image:

![image](trajectory_by_fame.jpg)

Here, we can see the path that is shown in the first image. It is very clear where the robot started as well as where it drove over time. Despite there not being any definite 'closed loops' in the enhanced version of the house, SLAM did an admirable job with pose estimation! You can ceratinly see the general shape of the robot as it is tracked. 