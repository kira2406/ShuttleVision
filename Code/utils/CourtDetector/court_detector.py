import cv2
import numpy as np
import os
import math

class CourtKeypointDetector():
    
    def save_image_to_folder(self, folder_name, filename, image):
        os.makedirs(folder_name, exist_ok=True)
        filepath = os.path.join(folder_name, filename)
        cv2.imwrite(filepath, image)
        
    def is_horizontal(self, line, delta_y):
        x1, y1, x2, y2 = line[0]
        return abs(y2-y1) < delta_y
    
    def is_vertical(self, line, delta_x):
        x1, y1, x2, y2 = line[0]
        return abs(x2-x1) < delta_x
    
    def segment_lines(self, lines, delta_x, delta_y):
        
        horizontal_lines = [line for line in lines if self.is_horizontal(line, delta_y)]
        vertical_lines = [line for line in lines if self.is_vertical(line, delta_x)]
        return horizontal_lines, vertical_lines
    
    def filterLines(self, segments, minLength, maxLength): 
        result = []
        for segment in segments: 
            for x1,y1,x2,y2 in segment:  
                if  minLength < math.dist([x1,y1] , [x2,y2]) < maxLength:
                    result.append(segment) 
        return result
    
    def getCourtLines(self, hsegments, vsegments): 
        h_result = [] 
        v_result = [] 
        for segment in hsegments: 
            for x1,y1,x2,y2 in segment:
                length = math.dist([x1, y1], [x2, y2])
                # Identified horizontal boundary lines using Brute Force
                if  (150.0 < length < 640 and y1 >= 250 and y2>= 250):  
                    h_result.append(segment)

        for segment in vsegments: 
            for x1,y1,x2,y2 in segment:
                # Identified horizontal boundary lines using Brute Force
                if 0.0<math.dist([x1,y1] , [x2,y2]): 
                    v_result.append(segment)   

        return h_result, v_result
    
    def find_intersection(self, line1, line2):
        # extract points
        x1, y1, x2, y2 = line1[0]
        x3, y3, x4, y4 = line2[0]
        # compute determinant
        Px = ((x1*y2 - y1*x2)*(x3-x4) - (x1-x2)*(x3*y4 - y3*x4))/  \
            ((x1-x2)*(y3-y4) - (y1-y2)*(x3-x4))
        Py = ((x1*y2 - y1*x2)*(y3-y4) - (y1-y2)*(x3*y4 - y3*x4))/  \
            ((x1-x2)*(y3-y4) - (y1-y2)*(x3-x4))

        return Px, Py
    
    def cluster_points(self, points, nclusters):
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
        _, _, centers = cv2.kmeans(points, nclusters, None, criteria, 10, cv2.KMEANS_PP_CENTERS)
        return centers
    
    def to_grayscale(self, frame, save_image, folder):
        gray_image = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        if save_image:
            self.save_image_to_folder(folder_name=folder,filename="step_1_grayscale_image.jpg", image= gray_image)
        return gray_image
    
    def threshold_white_pixels(self, gray_image):
        _, binary_image = cv2.threshold(gray_image, 180, 255, cv2.THRESH_BINARY)
        return binary_image
    
    def detect_edges(self, binary, gray, save_image, folder):
        median = np.median(gray)
        sigma = 0.33
        lower = int(max(0, (1.0 - sigma) * median))
        upper = int(min(255, (1.0 + sigma) * median))
        edges = cv2.Canny(binary, lower, upper, apertureSize=3)
        if save_image:
            self.save_image_to_folder(folder, "step_2_canny_edges.jpg", edges)
        return edges
    
    def detect_hough_lines(self, edges, save_image, folder):
        lines = cv2.HoughLinesP(edges, 1, np.pi / 90, 70, None, 10, 250)
        image_bgr = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
        if lines is not None:
            for l in lines:
                cv2.line(image_bgr, (l[0][0], l[0][1]), (l[0][2], l[0][3]), (0, 0, 255), 3, cv2.LINE_AA)
        if save_image:
            self.save_image_to_folder(folder, "step_3_hough_lines.jpg", image_bgr)
        return lines, image_bgr

    def visualize_segmented_lines(self, edges, lines, filename, save_image, folder):
        image = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
        for l in lines:
            cv2.line(image, (l[0][0], l[0][1]), (l[0][2], l[0][3]), (0, 0, 255), 3, cv2.LINE_AA)
        if save_image:
            self.save_image_to_folder(folder, filename, image)

    def get_filtered_court_lines(self, hor_lines, ver_lines):
        filtered_h = self.filterLines(hor_lines, 300, 550)
        filtered_v = self.filterLines(ver_lines, 200, 450)
        return self.getCourtLines(filtered_h, filtered_v)

    def visualize_court_lines(self, edges, h_lines, v_lines, filename, save_image, folder):
        image = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
        for l in v_lines:
            cv2.line(image, (l[0][0], l[0][1]), (l[0][2], l[0][3]), (0, 0, 255), 3, cv2.LINE_AA)
        for l in h_lines:
            cv2.line(image, (l[0][0], l[0][1]), (l[0][2], l[0][3]), (0, 0, 255), 3, cv2.LINE_AA)
        if save_image:
            self.save_image_to_folder(folder, filename, image)

    def get_intersection_points(self, h_lines, v_lines):
        Px, Py = [], []
        for h in h_lines:
            for v in v_lines:
                px, py = self.find_intersection(h, v)
                Px.append(px)
                Py.append(py)
        return Px, Py

    def visualize_intersections(self, edges, Px, Py, filename, save_image, folder):
        image = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
        for cx, cy in zip(Px, Py):
            cv2.circle(image, (int(round(cx)), int(round(cy))), 7, np.random.randint(0,255,3).tolist(), -1)
        if save_image:
            self.save_image_to_folder(folder, filename, image)

    def cluster_and_sort_points(self, Px, Py):
        P = np.float32(np.column_stack((Px, Py)))
        centers = self.cluster_points(P, nclusters=15)
        sorted_by_y = sorted(centers, key=lambda x: x[1])
        groups = [sorted_by_y[i:i + 5] for i in range(0, len(sorted_by_y), 5)]
        sorted_groups = [sorted(group, key=lambda x: x[0]) for group in groups]
        return [pt for group in sorted_groups for pt in group]

    def visualize_keypoints(self, edges, centers, filename, save_image, folder):
        image = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
        for idx, (cx, cy) in enumerate(centers):
            cv2.circle(image, (int(round(cx)), int(round(cy))), 7, [0, 0, 255], -1)
            cv2.putText(image, str(idx), (int(cx) + 10, int(cy) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        if save_image:
            self.save_image_to_folder(folder, filename, image)
        
        
    def get_keypoints(self, frame, save_image=False, folder="output/court_detection"):
        grayscale_image = self.to_grayscale(frame, save_image, folder)
        white_pixels = self.threshold_white_pixels(grayscale_image)
        edges = self.detect_edges(white_pixels, grayscale_image, save_image, folder)
        hough_lines, line_image = self.detect_hough_lines(edges, save_image, folder)

        hor_lines, ver_lines = self.segment_lines(hough_lines, 150, 10)
        self.visualize_segmented_lines(edges, ver_lines, "step_4_vertical_lines.jpg", save_image, folder)
        self.visualize_segmented_lines(edges, hor_lines, "step_5_horizontal_lines.jpg", save_image, folder)

        filtered_h_lines, filtered_v_lines = self.get_filtered_court_lines(hor_lines, ver_lines)

        self.visualize_court_lines(edges, filtered_h_lines, filtered_v_lines, "step_6_court_lines.jpg", save_image, folder)

        Px, Py = self.get_intersection_points(filtered_h_lines, filtered_v_lines)
        self.visualize_intersections(edges, Px, Py, "step_7_intersection_points.jpg", save_image, folder)

        sorted_centers = self.cluster_and_sort_points(Px, Py)
        self.visualize_keypoints(edges, sorted_centers, "step_8_court_keypoints.jpg", save_image, folder)

        return sorted_centers
        
        
        
        
        
        
        