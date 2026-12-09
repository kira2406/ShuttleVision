ShuttleVision-Badminton-Analytics

The project geenrates heatmap of player positions from badminton video footage.

Steps to Run
1. Place a badminton video footage into the "input" folder or you can use the existing sample_clip.mp4
2. Run `pip install -r requirements.txt` to install all the required python modules
3. Open a new terminal and run `sh run.sh`
The video gets processed and the outputs are stored in the 'output' folder.

Content of output folder
A new folder is created for each of the video file in the input folder
Inside each subfolder:
        - /court_detection :- contains step by step processing for court keypoint court_detection.
        - /intermediate :- contains  intermediate frames of the output video.
        - heatmap.mp4 :- The outpu video displaying the heat map and the original video paralelly.

Other Files:
- image_augmentation.ipynb :- This notebook was used to generate image augmentations on the dataset
- train_player_detection.ipynb :- This notebook was used for training the player_detection FasterRCNN model
- /utils :- Contains the court detector class which returns court keypoints for a given frame
- /models :- Contains helper functions for importing fasterRCNN Model and Dataset for training