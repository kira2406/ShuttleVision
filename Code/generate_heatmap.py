import os
import cv2
import torch
from utils.CourtDetector.court_detector import CourtKeypointDetector
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from models import get_model
import matplotlib.patches as mpatches
import pandas as pd

def detect_player_position(frame, player_detector, device):
    image_tensor = torch.from_numpy(frame).float().permute(2, 0, 1) / 255.0
    image_tensor = image_tensor.unsqueeze(0).to(device)
    
    with torch.no_grad():
        # get predictions from the model
        prediction = player_detector(image_tensor)
        
    boxes = prediction[0]['boxes'].cpu().numpy()
    scores = prediction[0]['scores'].cpu().numpy()
    labels = prediction[0]['labels'].cpu().numpy()

    # Filter out weak detections based on a threshold of 0.5)
    threshold = 0.5
    valid_indices = np.where(scores > threshold)[0]

    # Extract the valid bounding boxes and return them
    valid_boxes = boxes[valid_indices]
    valid_labels = labels[valid_indices]

    # Format the boxes into the COCO format [x1, y1, x2, y2]
    player_positions = []
    for box, class_id in zip(valid_boxes, valid_labels):
        x1, y1, x2, y2 = map(int, box)

        height = y2 - y1
        base_height = int(height * 0.1)
        base_y1 = y2 - base_height
        base_y2 = y2
        player_positions.append({
            'class_id': int(class_id),
            'center': [(x1 + x2) / 2, (base_y1 + base_y2) / 2]
        })
    
    return player_positions


def plot_kde_heatmap(player_data, court_image, original_frame, court_height, court_width, output_dir="output/intermediate"):
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 6.5), dpi=100)
    fig.patch.set_facecolor('black')
    
    ax1.imshow(cv2.cvtColor(original_frame, cv2.COLOR_BGR2RGB))
    ax1.set_title("Original Frame", color="white")
    ax1.axis('off')
    
    ax2.imshow(court_image, cmap="gray", extent=[0, court_width, court_height, 0])
    ax2.set_facecolor('black')

    for cid in player_data['class_id'].unique():
        subset = player_data[player_data['class_id'] == cid]
        
        if len(subset) >= 3 and subset[['x', 'y']].nunique().min() > 1:
            sns.kdeplot(
                x=subset['x'],
                y=subset['y'],
                fill=True,
                alpha=0.9,
                bw_adjust=0.8,
                cmap='mako' if cid == 1 else 'rocket',
                label=None,
                ax=ax2
            )
    ax2.set_xlim([0, court_width])
    ax2.set_ylim([court_height, 0])
    ax2.axis('off')
    
    mako_patch = mpatches.Patch(color=plt.get_cmap('mako')(0.5), label='Player 1 (Blue)')
    rocket_patch = mpatches.Patch(color=plt.get_cmap('rocket')(0.5), label='Player 2 (Red)')
    legend = ax2.legend(handles=[mako_patch, rocket_patch], loc='upper right', frameon=True)
    legend.get_frame().set_facecolor('black')
    for text in legend.get_texts():
        text.set_color("white")
        
    plt.subplots_adjust(wspace=0, hspace=0)
    plt.tight_layout(pad=0)
    filename = os.path.join(output_dir, f"kde_on_court.png")
    plt.savefig(filename, bbox_inches='tight', pad_inches=0)
    plt.close()
    
    return filename

def process_video(video_path, output_dir, player_detector, device, court_keypoint_detector, court_keypoints, thresh_court, court_width, court_height):

    reader = cv2.VideoCapture(video_path)
    total_frames = int(reader.get(cv2.CAP_PROP_FRAME_COUNT))
    H = None
    player_data = pd.DataFrame(columns=['frame', 'class_id', 'x', 'y'])
    frame_idx = 0
    OUTPUT_WIDTH = 1024
    OUTPUT_HEIGHT = 768
    output_video_path = os.path.join(output_dir, 'heatmap.mp4')
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(output_video_path, fourcc, 30, (OUTPUT_WIDTH, OUTPUT_HEIGHT))

    with tqdm(total=total_frames, desc="Processing video") as pbar:
        while True:
            ret, frame = reader.read()
            if not ret:
                break

            resized_image = cv2.resize(frame, (640, 640), interpolation=cv2.INTER_LINEAR)

            # Court Detection on the first frame of the video
            if frame_idx == 0:
                court_detection_folder = os.path.join(output_dir, "court_detection")
                os.makedirs(court_detection_folder, exist_ok=True)
                video_court_keypoints = court_keypoint_detector.get_keypoints(resized_image, save_image=True, folder=court_detection_folder)
                video_court_keypoints = np.array(video_court_keypoints)
                if court_keypoints.shape == (15,2):
                    H, _ = cv2.findHomography(video_court_keypoints, court_keypoints)

            # Player Detection on all the frames with homography transformation
            if H is not None:
                player_pos = detect_player_position(resized_image, player_detector, device)
                for player in player_pos:
                    class_id = player['class_id']
                    center = np.array([[player['center']]], dtype='float32')
                    projected = cv2.perspectiveTransform(center, H)[0][0]
                    x_proj, y_proj = projected
                    player_data.loc[len(player_data)] = [frame_idx, class_id, x_proj, y_proj]

            # PLotting the heatmap
            if frame_idx > 2:
                intermediate_dir = os.path.join(output_dir, "intermediate")
                os.makedirs(intermediate_dir, exist_ok=True)
                frame_filename = plot_kde_heatmap(player_data, thresh_court, frame, court_height, court_width, output_dir=intermediate_dir)

                # The processed frame might be of different resolution than the expected resolution
                # Padding the frames to match the required resolution of (1024, 768)
                processed_frame = cv2.imread(frame_filename)
                h, w, _ = processed_frame.shape
                padded_frame = np.zeros((OUTPUT_HEIGHT, OUTPUT_WIDTH, 3), dtype=np.uint8)
                y_offset = (OUTPUT_HEIGHT - h) // 2
                x_offset = (OUTPUT_WIDTH - w) // 2
                padded_frame[y_offset:y_offset + h, x_offset:x_offset + w] = processed_frame
                writer.write(padded_frame)

            frame_idx += 1
            pbar.update(1)
    reader.release()
    writer.release()

    print(f"Output video is saved in {output_video_path}")


    
def main():

    # Manually marked court keypoints from top view of court image
    court_keypoints = np.array([
        [27, 547], [49, 547], [175, 547], [301, 547], [323, 547],
        [27, 735], [49, 735], [175, 735], [301, 735], [323, 735],
        [27, 772], [49, 772], [175, 772], [301, 772], [323, 772],
    ], dtype=np.float32)
    print("\n=============================================")
    print("ShuttleVision: AI-Powered Badminton Analytics")
    print("=============================================\n")

    input_dir = "input"
    output_dir = "output"
    os.makedirs(output_dir, exist_ok=True)
    
    folder_path = "model_weights/player_detection/best_weights"
    files = os.listdir(folder_path)

    # Loading the .pth file from the model_weights fodler
    model_file = [f for f in files if f.endswith('.pth')][0]
    model_weights_path = os.path.join(folder_path, model_file)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    num_classes = 3

    player_detector = get_model(num_classes).to(device)
    player_detector.load_state_dict(torch.load(model_weights_path, map_location=device))
    player_detector.eval()
    print("Player Detector: Ready!")
    
    court_keypoint_detector = CourtKeypointDetector()
    court_image = cv2.imread('datasets/badminton_court.png')
    gray_court = cv2.cvtColor(court_image, cv2.COLOR_BGR2GRAY)
    _, thresh_court = cv2.threshold(gray_court, 200, 255, cv2.THRESH_BINARY)
    court_height, court_width = court_image.shape[:2]
    print("Court Keypoint Detector: Ready!\n")
    print("Processing videos from input directory\n")

    for video_file in os.listdir(input_dir):
        if video_file.endswith('.mp4'):
            video_path = os.path.join(input_dir, video_file)
            video_name = os.path.splitext(os.path.basename(video_path))[0]
            print("=======================================================")
            print(f"Processing {video_file}")
            print("=======================================================\n")
            output_dir = os.path.join('output', video_name)
            os.makedirs(output_dir, exist_ok=True)
            process_video(video_path, output_dir, player_detector, device, court_keypoint_detector, court_keypoints, thresh_court, court_width, court_height)

    print("All videos processed!")
    print("=======================================================\n")
    
    
    
    
    
if __name__ == "__main__":
    main()