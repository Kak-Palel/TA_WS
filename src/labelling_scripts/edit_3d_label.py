import os

BASE_BOX = "4wheel 0.00 0 0.00 0.00 0.00 0.00 0.00 1.80 4.87 2.05 48.39 -7.19 -1.00 1.72"
FOLDER_PATH = "/home/olel/Projects/TA/data/label_sedikit_kitti"
START_FRAME = 206
STOP_FRAME = 403
# STOP_FRAME = 13289

def write():
    # write the same line from start_frame to stop_frame in files inside folder_path
    for frame in range(START_FRAME, STOP_FRAME + 1):
        filename = str(frame).zfill(6) + ".txt"
        file_path = os.path.join(FOLDER_PATH, filename)
        with open(file_path, "a") as f:
            f.write(BASE_BOX + "\n")

def delete():
    # write the same line from start_frame to stop_frame in files inside folder_path
    for frame in range(START_FRAME, STOP_FRAME + 1):
        filename = str(frame).zfill(6) + ".txt"
        file_path = os.path.join(FOLDER_PATH, filename)
        with open(file_path, "r") as f:
            lines = f.readlines()
        with open(file_path, "w") as f:
            for i, line in enumerate(lines):
                if line.strip("\n") != BASE_BOX:
                    f.write(line)

# delete()
# write()