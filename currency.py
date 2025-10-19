import cv2
import numpy as np
import os

class CurrencyValidator:
    def __init__(self):
        # Initialize ORB detector
        self.orb = cv2.ORB_create(nfeatures=1000)
        
        # BFMatcher with Hamming distance
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        
        # Store templates (keypoints and descriptors)
        self.templates = {}
        
    def load_templates(self, template_folder):
        """Load genuine note templates"""
        print("Loading currency templates...")
        
        for filename in os.listdir(template_folder):
            if filename.endswith(('.jpg', '.png', '.jpeg')):
                filepath = os.path.join(template_folder, filename)
                img = cv2.imread(filepath, cv2.IMREAD_GRAYSCALE)
                
                if img is not None:
                    # Detect keypoints and compute descriptors
                    kp, des = self.orb.detectAndCompute(img, None)
                    
                    # Extract denomination from filename (e.g., "500.jpg" -> 500)
                    denomination = filename.split('.')[0]
                    self.templates[denomination] = {
                        'keypoints': kp,
                        'descriptors': des,
                        'image': img
                    }
                    print(f"Loaded template: {denomination} rupees")
        
        print(f"Total templates loaded: {len(self.templates)}")
    
    def validate_note(self, test_image_path, match_threshold=30):
        """Validate currency note"""
        # Read test image
        test_img = cv2.imread(test_image_path)
        if test_img is None:
            print("Error: Could not read test image")
            return None, None
        
        # Convert to grayscale
        test_gray = cv2.cvtColor(test_img, cv2.COLOR_BGR2GRAY)
        
        # Detect keypoints and compute descriptors
        kp_test, des_test = self.orb.detectAndCompute(test_gray, None)
        
        if des_test is None:
            print("No features detected in test image")
            return None, test_img
        
        # Match with each template
        best_match_count = 0
        best_denomination = None
        best_matches = None
        
        for denomination, template in self.templates.items():
            if template['descriptors'] is None:
                continue
            
            # Match descriptors
            matches = self.bf.match(template['descriptors'], des_test)
            
            # Sort matches by distance
            matches = sorted(matches, key=lambda x: x.distance)
            
            # Count good matches (distance < 50)
            good_matches = [m for m in matches if m.distance < 50]
            
            print(f"{denomination} rupees: {len(good_matches)} good matches")
            
            if len(good_matches) > best_match_count:
                best_match_count = len(good_matches)
                best_denomination = denomination
                best_matches = good_matches
        
        # Determine if note is genuine
        is_genuine = best_match_count >= match_threshold
        
        # Draw result on image
        result_img = test_img.copy()
        color = (0, 255, 0) if is_genuine else (0, 0, 255)
        text = f"GENUINE - Rs.{best_denomination}" if is_genuine else "FAKE or UNCLEAR"
        
        cv2.putText(result_img, text, (50, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 3)
        cv2.putText(result_img, f"Matches: {best_match_count}", (50, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        return {
            'is_genuine': is_genuine,
            'denomination': best_denomination if is_genuine else None,
            'match_count': best_match_count
        }, result_img

def main():
    # Create validator
    validator = CurrencyValidator()
    
    # Check if templates folder exists
    template_folder = "currency_templates"
    if not os.path.exists(template_folder):
        print(f"\nCreating '{template_folder}' folder...")
        os.makedirs(template_folder)
        print("\nIMPORTANT: Please add genuine currency note images to the 'currency_templates' folder")
        print("Name them as: 10.jpg, 20.jpg, 50.jpg, 100.jpg, 200.jpg, 500.jpg, 2000.jpg")
        print("\nTake clear, well-lit photos of genuine notes and save them in this folder.")
        return
    
    # Load templates
    validator.load_templates(template_folder)
    
    if len(validator.templates) == 0:
        print("\nNo templates found! Please add genuine currency images to 'currency_templates' folder")
        return
    
    # Choose mode
    print("\n=== Currency Validator ===")
    print("1. Validate from file")
    print("2. Validate from webcam")
    choice = input("Enter choice (1 or 2): ")
    
    if choice == "1":
        # File mode
        test_image = input("Enter path to test currency image: ")
        result, result_img = validator.validate_note(test_image)
        
        if result:
            print(f"\n--- RESULT ---")
            print(f"Status: {'GENUINE' if result['is_genuine'] else 'FAKE/UNCLEAR'}")
            if result['is_genuine']:
                print(f"Denomination: Rs. {result['denomination']}")
            print(f"Match Count: {result['match_count']}")
            
            # Display result
            cv2.imshow("Currency Validation Result", result_img)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
    
    elif choice == "2":
        # Webcam mode
        cap = cv2.VideoCapture(0)
        print("\nPress 'c' to capture and validate")
        print("Press 'q' to quit")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            cv2.putText(frame, "Press 'c' to capture note", (50, 50),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.imshow("Currency Validator - Webcam", frame)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('c'):
                # Save captured frame
                cv2.imwrite("temp_note.jpg", frame)
                
                # Validate
                result, result_img = validator.validate_note("temp_note.jpg")
                
                if result:
                    print(f"\n--- RESULT ---")
                    print(f"Status: {'GENUINE' if result['is_genuine'] else 'FAKE/UNCLEAR'}")
                    if result['is_genuine']:
                        print(f"Denomination: Rs. {result['denomination']}")
                    print(f"Match Count: {result['match_count']}")
                    
                    cv2.imshow("Validation Result", result_img)
                    cv2.waitKey(3000)  # Show for 3 seconds
            
            elif key == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()