# Multimodal 3d object detection

## target directory structure

1. utils
filled with utility files, like `lidar.py` for dealing with pointclouds, `leopard_camera.py` for dealing with images, model wrapper such as `boxer.py` and `wildet3d.py`, Im thinking maybe moving these model wrappers into separate directory that are filled with inference helpers (inference, preprocess and postprocess, annotations).

2. data
this include raw data and a bunch of scripts to do conversion and some quick utility I use to do some aligning and automated labelling scripts with custom logics for very niche cases. It is very cluttered and require further refactoring. supposedly, this directory contains
- datasets
- raw/rosbags, blobs, .tar.gz
- pytorch dataset classes that can be an input to pytorch dataloaders
the scripts should be in the scripts utility

3. scripts
I think we should separate this into different directories. scripts for dataset conversions, dataset preprocessing, model training, visualization scripts, eval, and misc for scripts like `build_gicp_odomery.py`, `create_box.py`, and also `apalahini.py`.

4. thirdparty
pretty straight forward, this would be a submodules in git. things like `boxer/`, `boxer_nuscenes/`, `cvat/`, `WildDet3D/`, `DEMO/`, and later I will also have some third party 3d object detection frameworks for evaluations.

5. src, build, install, log
maybe I should just remove this dir, this was supposed to be used for ros nodes. but the only ros nodes I have is a script that samples rosbag into a kitti format, but it is in python and I dont really need it to be a whole package lol.

6. rviz
for rviz configs (duh)

7. docs
filled with markdown files that can guide me to do some stuffs, mainly to explain the AI generated codes that has been infecting the codebase.
Also I think it would be cool to format this directory as a readthedocs format. maybe make this a submodule so it has its own repository, idk

8. weights
model weights if not thirdparty

## how I will work.
After I organize everything into folders, I will have a convention of using PYTHONPATH=`~/Projects/TA/` and ran eevrything in scripts and imports everything relative to the agreed PYTHONPATH. that way I can do a lot of small experiments with minimal cognitive and mental load of remembering where everything is.