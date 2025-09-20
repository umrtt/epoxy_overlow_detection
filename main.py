import cv2
import numpy as np
import os
import argparse
from pathlib import Path
import shutil

class CameraLensDefectDetector:
    def __init__(self, checking_distance=20, threshold_ratio=0.15, gaussian_blur_kernel=5):
        """
        Initialize the detector with configurable parameters
        
        Args:
            checking_distance (int): Distance from lens circle to create checking area
            threshold_ratio (float): Ratio for detecting abnormal areas (0-1)
            gaussian_blur_kernel (int): Kernel size for Gaussian blur preprocessing
        """
        self.checking_distance = checking_distance
        self.threshold_ratio = threshold_ratio
        self.gaussian_blur_kernel = gaussian_blur_kernel
        
    def preprocess_image(self, image):
        """
        Preprocess the input image for better circle detection
        
        Args:
            image: Input grayscale image
            
        Returns:
            Preprocessed image
        """
        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(image, (self.gaussian_blur_kernel, self.gaussian_blur_kernel), 0)
        
        # Apply adaptive histogram equalization for better contrast
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        enhanced = clahe.apply(blurred)
        
        return enhanced
    
    def detect_lens_circle(self, image):
        """
        Detect the outside circle of the camera lens
        
        Args:
            image: Input grayscale image
            
        Returns:
            tuple: (center_x, center_y, radius) or None if not detected
        """
        processed_img = self.preprocess_image(image)
        
        # Apply edge detection
        edges = cv2.Canny(processed_img, 50, 150, apertureSize=3)
        
        # Use HoughCircles to detect circles
        circles = cv2.HoughCircles(
            edges,
            cv2.HOUGH_GRADIENT,
            dp=1,
            minDist=int(min(image.shape) * 0.5),  # Minimum distance between circles
            param1=50,
            param2=30,
            minRadius=int(min(image.shape) * 0.1),  # Minimum radius
            maxRadius=int(min(image.shape) * 0.4)   # Maximum radius
        )
        
        if circles is not None:
            circles = np.round(circles[0, :]).astype("int")
            
            # If multiple circles detected, choose the largest one
            if len(circles) > 1:
                largest_circle = max(circles, key=lambda x: x[2])
                return (largest_circle[0], largest_circle[1], largest_circle[2])
            else:
                return (circles[0][0], circles[0][1], circles[0][2])
        
        return None
    
    def create_checking_mask(self, image_shape, center, inner_radius, outer_radius):
        """
        Create a mask for the checking area (annular region)
        
        Args:
            image_shape: Shape of the image (height, width)
            center: Center point (x, y) of circles
            inner_radius: Inner radius (lens circle radius)
            outer_radius: Outer radius (lens radius + checking distance)
            
        Returns:
            Binary mask for the checking area
        """
        mask = np.zeros(image_shape, dtype=np.uint8)
        
        # Create outer circle
        cv2.circle(mask, center, outer_radius, 255, -1)
        
        # Remove inner circle
        cv2.circle(mask, center, inner_radius, 0, -1)
        
        return mask
    
    def detect_foreign_material(self, image, mask):
        """
        Detect foreign material in the checking area
        
        Args:
            image: Input grayscale image
            mask: Binary mask for checking area
            
        Returns:
            bool: True if foreign material detected, False otherwise
        """
        # Apply mask to get only the checking area
        masked_image = cv2.bitwise_and(image, image, mask=mask)
        
        # Get pixel values in the checking area
        checking_pixels = masked_image[mask > 0]
        
        if len(checking_pixels) == 0:
            return False
        
        # Calculate statistics of the checking area
        mean_intensity = np.mean(checking_pixels)
        std_intensity = np.std(checking_pixels)
        
        # Define threshold for abnormal detection
        lower_threshold = mean_intensity - (std_intensity * 2)
        upper_threshold = mean_intensity + (std_intensity * 2)
        
        # Count pixels outside the normal range
        abnormal_pixels = np.sum((checking_pixels < lower_threshold) | 
                                (checking_pixels > upper_threshold))
        
        # Calculate ratio of abnormal pixels
        abnormal_ratio = abnormal_pixels / len(checking_pixels)
        
        return abnormal_ratio > self.threshold_ratio
    
    def visualize_detection(self, image, center, lens_radius, checking_radius, has_defect):
        """
        Create visualization of the detection process
        
        Args:
            image: Input image
            center: Center point of circles
            lens_radius: Radius of lens circle
            checking_radius: Radius of checking circle
            has_defect: Boolean indicating if defect was detected
            
        Returns:
            Visualization image
        """
        # Convert to color for visualization
        vis_image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        
        # Draw lens circle in blue
        cv2.circle(vis_image, center, lens_radius, (255, 0, 0), 2)
        
        # Draw checking circle in green
        cv2.circle(vis_image, center, checking_radius, (0, 255, 0), 2)
        
        # Draw center point
        cv2.circle(vis_image, center, 3, (0, 0, 255), -1)
        
        # Add status text
        status = "NG (Defect)" if has_defect else "OK (No Defect)"
        color = (0, 0, 255) if has_defect else (0, 255, 0)
        cv2.putText(vis_image, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        
        return vis_image
    
    def classify_image(self, image_path, output_dir, visualize=False):
        """
        Classify a single image and move it to appropriate folder
        
        Args:
            image_path: Path to input image
            output_dir: Output directory containing OK, NG, NA folders
            visualize: Whether to save visualization images
            
        Returns:
            tuple: (classification, details)
        """
        # Read image as grayscale
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            return "ERROR", "Could not read image"
        
        # Step 1: Detect lens circle
        circle_result = self.detect_lens_circle(image)
        
        if circle_result is None:
            # Step 3: Move to NA folder if circle not detected
            destination = os.path.join(output_dir, "NA", os.path.basename(image_path))
            shutil.copy2(image_path, destination)
            return "NA", "Could not detect lens circle"
        
        center_x, center_y, lens_radius = circle_result
        center = (center_x, center_y)
        checking_radius = lens_radius + self.checking_distance
        
        # Step 2: Create checking mask
        mask = self.create_checking_mask(image.shape, center, lens_radius, checking_radius)
        
        # Step 3: Detect foreign material
        has_defect = self.detect_foreign_material(image, mask)
        
        # Classify and move image
        if has_defect:
            classification = "NG"
            destination = os.path.join(output_dir, "NG", os.path.basename(image_path))
            details = f"Foreign material detected - Center: {center}, Radius: {lens_radius}"
        else:
            classification = "OK"
            destination = os.path.join(output_dir, "OK", os.path.basename(image_path))
            details = f"No defects detected - Center: {center}, Radius: {lens_radius}"
        
        shutil.copy2(image_path, destination)
        
        # Save visualization if requested
        if visualize:
            vis_image = self.visualize_detection(image, center, lens_radius, checking_radius, has_defect)
            vis_path = os.path.join(output_dir, "visualizations", 
                                   f"{classification}_{os.path.basename(image_path)}")
            cv2.imwrite(vis_path, vis_image)
        
        return classification, details
    
    def process_batch(self, input_dir, output_dir, visualize=False):
        """
        Process a batch of images
        
        Args:
            input_dir: Directory containing input images
            output_dir: Output directory
            visualize: Whether to save visualization images
            
        Returns:
            dict: Classification results summary
        """
        # Create output directories
        for folder in ["OK", "NG", "NA"]:
            os.makedirs(os.path.join(output_dir, folder), exist_ok=True)
        
        if visualize:
            os.makedirs(os.path.join(output_dir, "visualizations"), exist_ok=True)
        
        # Process images
        results = {"OK": 0, "NG": 0, "NA": 0, "ERROR": 0}
        detailed_results = []
        
        # Supported image extensions
        supported_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
        
        input_path = Path(input_dir)
        image_files = [f for f in input_path.iterdir() 
                      if f.suffix.lower() in supported_extensions]
        
        for image_file in image_files:
            print(f"Processing: {image_file.name}")
            
            classification, details = self.classify_image(
                str(image_file), output_dir, visualize
            )
            
            results[classification] += 1
            detailed_results.append({
                "filename": image_file.name,
                "classification": classification,
                "details": details
            })
            
            print(f"  Result: {classification} - {details}")
        
        return results, detailed_results

def main():
    parser = argparse.ArgumentParser(description="Camera Lens Defect Detection")
    parser.add_argument("input_dir", help="Input directory containing images")
    parser.add_argument("output_dir", help="Output directory for classified images")
    parser.add_argument("--checking-distance", type=int, default=20,
                       help="Distance from lens circle for checking area (default: 20)")
    parser.add_argument("--threshold-ratio", type=float, default=0.15,
                       help="Ratio threshold for abnormal detection (default: 0.15)")
    parser.add_argument("--visualize", action="store_true",
                       help="Save visualization images")
    
    args = parser.parse_args()
    
    # Create detector
    detector = CameraLensDefectDetector(
        checking_distance=args.checking_distance,
        threshold_ratio=args.threshold_ratio
    )
    
    # Process images
    print("Starting batch processing...")
    results, detailed_results = detector.process_batch(
        args.input_dir, args.output_dir, args.visualize
    )
    
    # Print summary
    print("\n" + "="*50)
    print("PROCESSING SUMMARY")
    print("="*50)
    total_images = sum(results.values())
    print(f"Total images processed: {total_images}")
    for classification, count in results.items():
        percentage = (count / total_images * 100) if total_images > 0 else 0
        print(f"{classification}: {count} ({percentage:.1f}%)")
    
    print(f"\nImages have been classified and moved to:")
    print(f"  OK folder: {os.path.join(args.output_dir, 'OK')}")
    print(f"  NG folder: {os.path.join(args.output_dir, 'NG')}")
    print(f"  NA folder: {os.path.join(args.output_dir, 'NA')}")
    
    if args.visualize:
        print(f"  Visualizations: {os.path.join(args.output_dir, 'visualizations')}")

if __name__ == "__main__":
    main()