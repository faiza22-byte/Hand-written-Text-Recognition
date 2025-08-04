import cv2
import os
import pandas as pd
import numpy as np
import re  # Import for regular expressions

# Define paths
input_folder = "../top_halves/"
output_folder = "./results/"
csv_output_path = "./boxes.csv"
template_path = "./template.jpg"

# Ensure output folder exists
os.makedirs(output_folder, exist_ok=True)

def enhance_for_matching(image):
    """
    Enhance image to improve template matching accuracy.
    """
    # Convert image to grayscale
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Apply histogram equalization to improve contrast
    enhanced_image = cv2.equalizeHist(gray_image)
    
    # Reduce noise with Gaussian blur
    blurred_image = cv2.GaussianBlur(enhanced_image, (5, 5), 0)
    
    # Sobel edge detection
    sobel_x = cv2.Sobel(blurred_image, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(blurred_image, cv2.CV_64F, 0, 1, ksize=3)
    
    # Combine the Sobel X and Y edges
    edge_magnitude = cv2.magnitude(sobel_x, sobel_y)
    
    # Normalize edge detection result
    edge_magnitude = np.uint8(np.absolute(edge_magnitude))
    
    # Perform adaptive thresholding for sharper image edges
    _, thresholded_image = cv2.threshold(blurred_image, 128, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    return thresholded_image

def numerical_sort(filename):
    """
    Extract numeric part from filename for sorting.
    """
    match = re.search(r'\d+', filename)
    return int(match.group()) if match else float('inf')  # Use 'inf' if no number found to place it at the end

def locate_template_in_image(image, template):
    """
    Locate the template in the image and identify the positions of roll number and name.
    """
    # Preprocess the image
    preprocessed_image = enhance_for_matching(image)

    # Convert template to grayscale
    template_gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)

    # Perform template matching
    match_result = cv2.matchTemplate(preprocessed_image, template_gray, cv2.TM_CCOEFF_NORMED)
    _, max_match_value, _, max_location = cv2.minMaxLoc(match_result)

    # If match is weak, return empty boxes
    if max_match_value < 0.5:
        return [0, 0, 0, 0], [0, 0, 0, 0]

    # Determine the top-left corner of the matched template
    match_x, match_y = max_location

    # Offsets for roll-number and name boxes relative to the matched template
    roll_number_box_offset = (-250, -50, 280, 60)
    name_box_offset = (160, -50, 280, 60)

    # Calculate bounding boxes for roll number and name
    roll_number_box = [
        match_y + roll_number_box_offset[1],
        match_x + roll_number_box_offset[0],
        match_y + roll_number_box_offset[1] + roll_number_box_offset[3],
        match_x + roll_number_box_offset[0] + roll_number_box_offset[2]
    ]

    name_box = [
        match_y + name_box_offset[1],
        match_x + name_box_offset[0],
        match_y + name_box_offset[1] + name_box_offset[3],
        match_x + name_box_offset[0] + name_box_offset[2]
    ]

    return roll_number_box, name_box

def draw_detected_boxes(image, roll_number_box, name_box):
    """
    Draw rectangles on the image to highlight the detected boxes for roll number and name.
    """
    if roll_number_box != [0, 0, 0, 0]:
        cv2.rectangle(image, (roll_number_box[1], roll_number_box[0]),
                      (roll_number_box[3], roll_number_box[2]), (0, 255, 0), 2)

    if name_box != [0, 0, 0, 0]:
        cv2.rectangle(image, (name_box[1], name_box[0]),
                      (name_box[3], name_box[2]), (0, 255, 0), 2)

    return image

def process_all_images(input_folder, output_folder, template_path):
    """
    Process each image in the input folder, detect boxes, and save results.
    """
    # Load template image
    template = cv2.imread(template_path)
    if template is None:
        raise FileNotFoundError(f"Template image not found at {template_path}. Please check the path.")
    
    # Filter image files and sort numerically
    image_files = [f for f in os.listdir(input_folder) if f.endswith(('.jpg', '.png'))]
    image_files = sorted(image_files, key=numerical_sort)

    # Initialize results list
    detection_results = []

    for filename in image_files:
        image_path = os.path.join(input_folder, filename)
        image = cv2.imread(image_path)

        if image is None:
            print(f"Warning: Unable to read image {filename}. Skipping.")
            continue

        # Find bounding boxes for roll number and name
        roll_number_box, name_box = locate_template_in_image(image, template)

        # Annotate the image with bounding boxes
        annotated_image = draw_detected_boxes(image, roll_number_box, name_box)

        # Save the annotated image to the output folder
        output_image_path = os.path.join(output_folder, filename)
        cv2.imwrite(output_image_path, annotated_image)

        # Append the detected bounding box coordinates to the results
        detection_results.append([filename, *roll_number_box, *name_box])

    # Save results to a space-separated CSV file
    result_dataframe = pd.DataFrame(detection_results, columns=[ 
        "ImageName",
        "Roll_TopLeft_Y", "Roll_TopLeft_X", "Roll_BottomRight_Y", "Roll_BottomRight_X",
        "Name_TopLeft_Y", "Name_TopLeft_X", "Name_BottomRight_Y", "Name_BottomRight_X"
    ])
    result_dataframe.to_csv(csv_output_path, index=False, header=False, sep=" ")
    print(f"Processing complete. Results saved in '{output_folder}' and '{csv_output_path}'.")

if __name__ == "__main__":
    process_all_images(input_folder, output_folder, template_path)
