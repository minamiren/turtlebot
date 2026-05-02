import cv2
import numpy as np
import os
import time
#pip install opencv-python

# To fully understand how VSLAM works under the hood, follow the two lecture videos below and implement a visual odometry pipeline in Python. 
# You may use any combination of OpenCV, PyTorch, RVC3-Python, or FilterPy.

# Your implementation should demonstrate:

#     ORB (or similar) feature detection and matching
#     Essential matrix estimation and decomposition
#     Triangulation of 3D landmarks
#     Camera trajectory estimation

# Use the KITTI odometry dataset for evaluation, available here. Compare your estimated trajectory against the ground truth.

#     Note: You may alternatively work with the Python bindings of StellaVSLAM, but you must understand the associated C++ code and 
#     document what each called C++ function does in your report. 

def getCalibrationData(dataset_path):
    focal = 0.0
    pp = (0.0, 0.0)
    calibration_file_path = os.path.join(dataset_path, "calib.txt")
    try:
        with open(calibration_file_path, 'r') as myfile:
            for line in myfile:
                values = line.split()
                if len(values) >= 8:
                    focal = float(values[1])
                    pp_x = float(values[3])
                    pp_y = float(values[7])
                    pp = (pp_x, pp_y)
                    break
    except Exception as e:
        print(f"Unable to open file: {e}")
    return focal, pp

def featureTracking(img_1, img_2, points1):
    points2 = []
    status = []
    # this function automatically gets rid of points for which tracking fails
    window_size = (21, 21)
    term_criteria = (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 30, 0.01)

    points2, status, err = cv2.calcOpticalFlowPyrLK(img_1, img_2, points1, None, winSize=window_size, maxLevel=2, criteria=term_criteria)
    # print(f"Tracked {len(points2)} features from previous frame to current frame.")
    # getting rid of points for which the KLT tracking failed or those who have gone outside the frame
    index_correction = 0
    for i in range(len(status)):
        pt = points2[i - index_correction]
        if (status[i] == 0) or (pt[0] < 0) or (pt[1] < 0):
            if (pt[0] < 0) or (pt[1] < 0):
                status[i] = 0
            np.delete(points1, i-index_correction)
            np.delete(points2, i-index_correction)
            index_correction += 1

    return points2, status

def featureDetection(img_1):
    # uses FAST for feature detections
    keypoints_1 = []
    fast_threshold = 30
    non_max_suppression = True
    keypoints_1 = cv2.FastFeatureDetector_create(fast_threshold, non_max_suppression, type=cv2.FAST_FEATURE_DETECTOR_TYPE_9_16).detect(img_1, None)
    points1 = cv2.KeyPoint_convert(keypoints_1)
    # print(f"Detected {len(points1)} features in the first frame.")
    return points1

def getAbsoluteScale(frame_id):
    dataset_path = "./dataset/poses/00.txt"
    x, y, z = 0, 0, 0
    x_prev, y_prev, z_prev = 0, 0, 0
    try:
        with open(dataset_path, 'r') as myfile:
            for i, line in enumerate(myfile):
                if i > frame_id:
                    break
                z_prev = z
                x_prev = x
                y_prev = y
                values = line.split()
                if len(values) >= 12:
                    z = float(values[11])
                    y = float(values[7])
                    x = float(values[3])
    except Exception as e:
        print(f"Unable to open file: {e}")
        return 0

    return ((x - x_prev) ** 2 + (y - y_prev) ** 2 + (z - z_prev) ** 2) ** 0.5

def run(dataset_path):
    print("Running visual odometry on dataset:", dataset_path)
    MAX_FRAME = 1000
    MIN_NUM_FEAT = 2000
    # This function will implement the visual odometry pipeline as described in the C++ code.
    # It will read images, detect and track features, estimate pose, and visualize the trajectory.
    # The implementation will be done in Python using OpenCV and other relevant libraries.
    # Due to the complexity of the visual odometry pipeline, the full implementation will be quite extensive and is not provided here. However, the main steps will include:
    # 1. Reading the first two frames and converting them to grayscale.
    # 2. Detecting features in the first frame and tracking them to the second frame.
    # 3. Estimating the essential matrix and recovering the pose (R, t).
    # 4. Iterating through the remaining frames, tracking features, estimating pose, and updating the trajectory.
    # 5. Visualizing the trajectory and the current frame.

#   Mat img_1, img_2;
#   Mat R_f, t_f; // the final rotation and tranlation vectors containing the camera pose

    scale = 1.00
    font_face = cv2.FONT_HERSHEY_PLAIN
    font_scale = 1
    thickness = 1
    text_org = (10, 50)
    filename1 = os.path.join(dataset_path, "image_0", "000000.png")
    filename2 = os.path.join(dataset_path, "image_0", "000001.png")
    img_1_c = cv2.imread(filename1)
    img_2_c = cv2.imread(filename2)
    print("starting visual odometry with first two frames:", filename1, filename2)

    if img_1_c is None or img_2_c is None:
        print("Error reading images!")
        return -1

    # greyscale images
    img_1 = cv2.cvtColor(img_1_c, cv2.COLOR_BGR2GRAY)
    img_2 = cv2.cvtColor(img_2_c, cv2.COLOR_BGR2GRAY)

    # feature detection and tracking
    points1 = featureDetection(img_1).astype(np.float32)
    points2, status = featureTracking(img_1, img_2, points1)
    points2 = points2.astype(np.float32)
    focal, pp = getCalibrationData(dataset_path)

    # recovering the pose and the essential matrix
    E, mask = cv2.findEssentialMat(points2, points1, focal, pp, cv2.RANSAC, 0.999, 1.0)
    _, R, t, mask = cv2.recoverPose(E, points2, points1, focal = focal, pp = pp, mask = mask)
    prev_image = img_2
    prev_features = points2

    R_f = R.copy()
    t_f = t.copy()

    begin = time.time()
    cv2.namedWindow("Road facing Egomotion camera", cv2.WINDOW_AUTOSIZE) # Camera Display Window
    cv2.namedWindow("Trajectory", cv2.WINDOW_AUTOSIZE)                   # Trajectory Display Window

    traj = np.zeros((600, 600, 3), dtype=np.uint8)

    print("Starting visual odometry loop...")
    for num_frame in range(2, MAX_FRAME, 1):
        filename = os.path.join(dataset_path, "image_0", f"{num_frame:06d}.png")
        curr_image_c = cv2.imread(filename)
        ground_truth_file = "dataset/poses/00.txt"
        if curr_image_c is None:
            print(f"Error reading image: {filename}")
            continue
        curr_image = cv2.cvtColor(curr_image_c, cv2.COLOR_BGR2GRAY)
        curr_features, status = featureTracking(prev_image, curr_image, prev_features)
        # print("first five tracked features (x, y):", curr_features[:5])

        E, mask = cv2.findEssentialMat(curr_features, prev_features, focal, pp, cv2.RANSAC, 0.999, 1.0)
        _, R, t, mask = cv2.recoverPose(E, curr_features, prev_features, focal = focal, pp = pp, mask = mask)

        scale = getAbsoluteScale(num_frame)

        if (scale > 0.1) and (t[2][0] > t[0][0]) and (t[2][0] > t[1][0]):
            # print(f"Frame {num_frame}: Valid scale = {scale:.2f}")
            # print(f"Translation vector (t):\n{t.flatten()}")
            # print(f"Rotation matrix (R):\n{R}")
            t_f = t_f + scale * (R_f @ t) # t_final = t_previous + scale * (R_previous * t_current)
            R_f = R @ R_f                 # R_final = R_current * R_previous
        #     print(f"Updated translation vector (t_f):\n{t_f.flatten()}")
        #     print(f"Updated rotation matrix (R_f):\n{R_f}")
        # else:
        #     print(f"Frame {num_frame}: Invalid scale = {scale:.2f} or translation vector (t) values, skipping update.")
        #     print(f"Translation vector (t):\n{t.flatten()}")

        print("t_f:", t_f.flatten())
        print("R_f:\n", R_f)
        if len(prev_features) < MIN_NUM_FEAT or num_frame % 20 == 0:
            prev_features = featureDetection(prev_image)
            prev_features, status = featureTracking(prev_image, curr_image, prev_features)

        prev_image = curr_image.copy()
        prev_features = curr_features

        x = int(t_f[0][0]) + 300      # offset for easier visualisation
        y = int(-1 * t_f[2][0]) + 500 # -1 inversion and offset for easier visualisation
        # print("transition vector (t_f):", t_f.flatten())
        # print("rotation matrix (R_f):\n", R_f)
        # print(f"Frame: {num_frame}, Scale: {scale:.2f}, Coordinates: x = {t_f[0][0]:.2f}m, y = {t_f[1][0]:.2f}m, z = {t_f[2][0]:.2f}m")
        # position is resulting in a straight line but shouldn't. why?
        
        cv2.circle(traj, (x, y), 1, (0, 0, 255), 2, cv2.LINE_AA)

        cv2.rectangle(traj, (10, 30), (550, 50), (0, 0, 0), cv2.FILLED)
        # text = f"Coordinates: x = {t_f[0]:.02f}m y = {t_f[1]:.02f}m z = {t_f[2]:.02f}m"
        text = f"Coordinates: x = {t_f[0][0]:.02f}m y = {t_f[1][0]:.02f}m z = {t_f[2][0]:.02f}m"
        cv2.putText(traj, text, text_org, font_face, font_scale, (255, 255, 255), thickness)
        # display ground truth trajectory
        gt_x, gt_y, gt_z = 0, 0, 0
        try:
            with open(ground_truth_file, 'r') as myfile:
                for i, line in enumerate(myfile):
                    if i > num_frame:
                        break
                    values = line.split()
                    if len(values) >= 12:
                        gt_y = float(values[11])
                        gt_x = float(values[3])
        except Exception as e:
            print(f"Unable to open ground truth file: {e}")
        gt_x_vis = int(gt_x) + 300
        gt_y_vis = int(-1 * gt_y) + 500
        # Ground truth trajectory in green
        cv2.circle(traj, (gt_x_vis, gt_y_vis), 1, (0, 255, 0), 2)

        cv2.imshow("Road facing Egomotion camera", curr_image_c)
        cv2.imshow("Trajectory", traj)
        cv2.waitKey(1)
    return 0

    

if __name__ == "__main__":
    print("Visual odometry main")
    dataset_path = "./dataset/sequences/00"
    run(dataset_path)