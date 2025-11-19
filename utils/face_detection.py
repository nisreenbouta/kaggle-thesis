"""
Face detection and alignment utilities using MTCNN or Dlib
"""
import cv2
import numpy as np
from PIL import Image
import torch
from facenet_pytorch import MTCNN

# Dlib is optional - only needed if using Dlib method
try:
    import dlib
    DLIB_AVAILABLE = True
except ImportError:
    DLIB_AVAILABLE = False
    dlib = None


class FaceDetector:
    """Face detection and alignment wrapper"""
    def __init__(self, method="MTCNN", device="cpu"):
        self.method = method
        self.device = device
        
        if method == "MTCNN":
            self.detector = MTCNN(
                image_size=224,
                margin=0,
                min_face_size=40,
                thresholds=[0.6, 0.7, 0.7],
                factor=0.709,
                post_process=False,
                device=device
            )
        elif method == "Dlib":
            if not DLIB_AVAILABLE:
                raise ImportError(
                    "dlib is not installed. Please install it with: py -m pip install dlib\n"
                    "Or use MTCNN instead by setting FACE_DETECTOR = 'MTCNN' in config.py"
                )
            # Dlib face detector and landmark predictor
            self.detector = dlib.get_frontal_face_detector()
            # Note: You need to download shape_predictor_68_face_landmarks.dat
            # from http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2
            try:
                self.predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")
            except:
                print("Warning: shape_predictor_68_face_landmarks.dat not found. "
                      "Dlib alignment will not work. Using basic detection only.")
                self.predictor = None
        else:
            raise ValueError(f"Unknown face detection method: {method}")
    
    def detect_and_align(self, image):
        """
        Detect and align face in image
        
        Args:
            image: PIL Image or numpy array
            
        Returns:
            aligned_face: PIL Image of aligned face, or None if no face detected
        """
        if isinstance(image, np.ndarray):
            image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        
        if self.method == "MTCNN":
            return self._detect_mtcnn(image)
        elif self.method == "Dlib":
            return self._detect_dlib(image)
    
    def _detect_mtcnn(self, image):
        """MTCNN face detection and alignment"""
        try:
            # MTCNN returns aligned face directly
            face = self.detector(image)
            if face is not None:
                # Convert tensor to PIL Image
                if isinstance(face, torch.Tensor):
                    face = face.permute(1, 2, 0).cpu().numpy()
                    face = (face * 255).astype(np.uint8)
                    face = Image.fromarray(face)
                return face
            return None
        except Exception as e:
            print(f"MTCNN detection error: {e}")
            return None
    
    def _detect_dlib(self, image):
        """Dlib face detection and alignment"""
        try:
            # Convert PIL to numpy array
            img_array = np.array(image)
            gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
            
            # Detect faces
            faces = self.detector(gray)
            
            if len(faces) == 0:
                return None
            
            # Use first detected face
            face = faces[0]
            
            # Get landmarks if predictor is available
            if self.predictor is not None:
                landmarks = self.predictor(gray, face)
                aligned_face = self._align_face_dlib(img_array, landmarks)
            else:
                # Simple crop without alignment
                x, y, w, h = face.left(), face.top(), face.width(), face.height()
                aligned_face = img_array[y:y+h, x:x+w]
            
            # Resize to 224x224
            aligned_face = Image.fromarray(aligned_face)
            aligned_face = aligned_face.resize((224, 224), Image.LANCZOS)
            
            return aligned_face
        except Exception as e:
            print(f"Dlib detection error: {e}")
            return None
    
    def _align_face_dlib(self, img, landmarks):
        """Align face using dlib landmarks"""
        # Get eye landmarks
        left_eye = np.array([landmarks.part(36).x, landmarks.part(36).y])
        right_eye = np.array([landmarks.part(45).x, landmarks.part(45).y])
        
        # Calculate angle
        dy = right_eye[1] - left_eye[1]
        dx = right_eye[0] - left_eye[0]
        angle = np.degrees(np.arctan2(dy, dx))
        
        # Calculate center
        eye_center = ((left_eye[0] + right_eye[0]) // 2,
                     (left_eye[1] + right_eye[1]) // 2)
        
        # Rotate image
        rotation_matrix = cv2.getRotationMatrix2D(eye_center, angle, 1.0)
        aligned = cv2.warpAffine(img, rotation_matrix, (img.shape[1], img.shape[0]),
                                flags=cv2.INTER_LINEAR)
        
        # Crop face region
        face_rect = dlib.rectangle(
            int(landmarks.part(0).x * 0.9),
            int(min(landmarks.part(19).y, landmarks.part(24).y) * 0.9),
            int(landmarks.part(16).x * 1.1),
            int(landmarks.part(8).y * 1.1)
        )
        
        x, y, w, h = face_rect.left(), face_rect.top(), face_rect.width(), face_rect.height()
        aligned_face = aligned[y:y+h, x:x+w]
        
        return aligned_face

