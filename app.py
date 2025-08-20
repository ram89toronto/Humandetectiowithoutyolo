import streamlit as st
import cv2
import supervision as sv
from rfdetr import RFDETRMedium  # Updated: Use Medium instead of Base
from rfdetr.util.coco_classes import COCO_CLASSES
import numpy as np
from PIL import Image
import time
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration with modern theme
st.set_page_config(
    page_title="Human Detection App",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 1rem 0;
    }
    .warning-box {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 1rem 0;
    }
    .info-box {
        background-color: #d1ecf1;
        border: 1px solid #bee5eb;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Title with custom styling
st.markdown('<h1 class="main-header">👤 Human Detection via Webcam</h1>', unsafe_allow_html=True)
st.markdown("### Real-time human detection using state-of-the-art RF-DETR Medium model")

# Constants
HUMAN_CLASS_ID = 0  # COCO class ID for 'person'
DEFAULT_CONFIDENCE = 0.5
MIN_CONFIDENCE = 0.1
MAX_CONFIDENCE = 1.0
RECOMMENDED_RESOLUTION = 672  # Must be divisible by 56

@st.cache_resource(show_spinner="Loading RF-DETR Medium model...")
def load_model():
    """Load and cache the RF-DETR Medium model with optimization"""
    try:
        logger.info("Loading RF-DETR Medium model...")
        # Use RFDETRMedium instead of RFDETRBase (deprecated)
        model = RFDETRMedium(
            num_classes=80,  # COCO classes
            resolution=RECOMMENDED_RESOLUTION  # Must be divisible by 56
        )
        
        # Apply inference optimization for better performance
        model.optimize_for_inference()
        
        logger.info("Model loaded and optimized successfully")
        return model
    except Exception as e:
        logger.error(f"Error loading model: {e}")
        st.error(f"Failed to load RF-DETR Medium model: {str(e)}")
        return None


def get_human_class_index(model: "RFDETRMedium") -> int:
    """Return the model's class index corresponding to 'person'. Defaults to 0 if unknown.
    RF-DETR typically exposes model.class_names as {index: name}.
    """
    try:
        if hasattr(model, "class_names") and isinstance(model.class_names, dict):
            lower_map = {name.lower(): idx for idx, name in model.class_names.items()}
            return int(lower_map.get("person", 0))
    except Exception:
        pass
    return 0


def filter_human_detections(detections, human_class_index: int):
    """Filter detections to only include humans by model class index."""
    if detections is None or len(detections) == 0:
        return detections
    human_mask = detections.class_id == human_class_index
    return detections[human_mask]


def process_frame(frame, model, threshold, human_class_index: int):
    """Process a single frame and return annotated image with detections"""
    try:
        # Ensure frame is in correct format
        if frame is None:
            return None, None
        
        # Convert BGR to RGB for model input (make a copy to avoid negative strides)
        rgb_frame = frame[:, :, ::-1].copy()
        
        # Get detections with optimized model
        detections = model.predict(rgb_frame, threshold=threshold)
        
        # Filter for human detections only
        human_detections = filter_human_detections(detections, human_class_index)
        
        # Create labels for humans only
        labels = [
            f"Human {confidence:.2f}"
            for confidence in human_detections.confidence
        ]
        
        # Annotate frame with better styling
        annotated_frame = frame.copy()
        
        # Use custom colors for better visibility
        box_annotator = sv.BoxAnnotator(
            thickness=3
        )
        # LabelAnnotator in some supervision versions doesn't accept text_* or color in __init__
        label_annotator = sv.LabelAnnotator()
        
        annotated_frame = box_annotator.annotate(annotated_frame, human_detections)
        annotated_frame = label_annotator.annotate(annotated_frame, human_detections, labels)
        
        return annotated_frame, human_detections
        
    except Exception as e:
        logger.error(f"Error processing frame: {e}")
        st.error(f"Error processing image: {str(e)}")
        return frame, None

def display_detection_metrics(detections):
    """Display detection metrics in a nice format"""
    if detections is None or len(detections) == 0:
        st.markdown('<div class="warning-box">⚠️ No humans detected</div>', unsafe_allow_html=True)
        return
    
    st.markdown('<div class="success-box">✅ Humans detected successfully!</div>', unsafe_allow_html=True)
    
    # Display metrics
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Humans Detected", len(detections))
    
    with col2:
        avg_confidence = np.mean(detections.confidence)
        st.metric("Avg Confidence", f"{avg_confidence:.2f}")
    
    with col3:
        max_confidence = np.max(detections.confidence)
        st.metric("Max Confidence", f"{max_confidence:.2f}")
    
    # Detailed detection info
    st.subheader("📋 Detection Details")
    for i, (confidence, bbox) in enumerate(zip(detections.confidence, detections.xyxy)):
        with st.expander(f"Human {i+1} - Confidence: {confidence:.2f}"):
            st.write(f"**Bounding Box:** {bbox.tolist()}")
            st.write(f"**Confidence Score:** {confidence:.3f}")

def main():
    # Initialize session state
    if 'detection_count' not in st.session_state:
        st.session_state.detection_count = 0
    
    # Sidebar configuration
    st.sidebar.header("⚙️ Detection Settings")
    
    # Model information
    st.sidebar.markdown('<div class="info-box">', unsafe_allow_html=True)
    st.sidebar.write("**Model:** RF-DETR Medium")
    st.sidebar.write("**Status:** Latest API (v1.2.1+)")
    st.sidebar.write("**Optimization:** Enabled")
    st.sidebar.markdown('</div>', unsafe_allow_html=True)
    
    # Confidence threshold slider with better UX
    confidence_threshold = st.sidebar.slider(
        "Confidence Threshold",
        min_value=MIN_CONFIDENCE,
        max_value=MAX_CONFIDENCE,
        value=DEFAULT_CONFIDENCE,
        step=0.05,
        help="Minimum confidence score for detections. Higher values = fewer but more confident detections."
    )
    
    # Model status
    st.sidebar.subheader(" Model Status")
    model = load_model()
    
    if model is None:
        st.sidebar.error("❌ Model not loaded")
        st.stop()
    else:
        st.sidebar.success("✅ RF-DETR Medium loaded & optimized")
    
    # Determine the human class index from the model
    human_class_index = get_human_class_index(model)

    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("📹 Live Detection")
        
        # Camera input with better error handling
        try:
            camera_input = st.camera_input(
                "Take a picture for detection",
                help="Click the camera button to capture an image for human detection"
            )
        except Exception as e:
            st.error(f"Camera access error: {str(e)}")
            st.info("Please ensure camera permissions are granted and try again.")
            camera_input = None
        
        if camera_input is not None:
            # Convert PIL image to OpenCV format
            try:
                pil_image = Image.open(camera_input)
                opencv_image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
                
                # Process the image
                with st.spinner("Processing image with RF-DETR Medium..."):
                    annotated_image, detections = process_frame(
                        opencv_image, model, confidence_threshold, human_class_index
                    )
                
                if annotated_image is not None:
                    # Convert back to RGB for display
                    display_image = cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB)
                    
                    # Display the annotated image
                    st.image(
                        display_image, 
                        caption=f"Detection Results (Threshold: {confidence_threshold})", 
                        use_container_width=True
                    )
                    
                    # Display detection metrics
                    display_detection_metrics(detections)
                    
                    # Update session state
                    st.session_state.detection_count += 1
                
            except Exception as e:
                st.error(f"Error processing camera input: {str(e)}")
    
    with col2:
        st.subheader(" App Information")
        
        # Model information
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.write("**Model:** RF-DETR Medium (Latest)")
        st.write(f"**Confidence Threshold:** {confidence_threshold}")
        st.write("**Detection Class:** Human (Person)")
        st.write(f"**Total Detections:** {st.session_state.detection_count}")
        st.write(f"**Resolution:** {RECOMMENDED_RESOLUTION}x{RECOMMENDED_RESOLUTION}")
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Instructions
        st.subheader("🎯 How to Use")
        st.markdown("""
        1. **📸 Take Photo**: Click the camera button
        2. **⚙️ Adjust Settings**: Use sidebar controls
        3. **👀 View Results**: Check detection boxes and metrics
        4. **🔄 Repeat**: Take multiple photos as needed
        """)
        
        # Technical details
        with st.expander("🔬 Technical Details"):
            st.write("**Framework:** Streamlit + RF-DETR Medium")
            st.write("**Computer Vision:** OpenCV + Supervision")
            st.write("**Model Type:** Transformer-based object detection")
            st.write("**Optimization:** `optimize_for_inference()` enabled")
            st.write(f"**Available Classes:** {len(COCO_CLASSES)} COCO classes")
            st.write("**API Version:** Latest (v1.2.1+)")
        
        # COCO classes info
        with st.expander("📋 COCO Classes (First 20)"):
            st.write("This app focuses on human detection (class ID: 0)")
            # COCO_CLASSES is a dictionary, not a list
            class_items = list(COCO_CLASSES.items())[:20]
            for class_id, class_name in class_items:
                # Highlight by name to avoid ID mismatches between COCO ids and model indices
                if str(class_name).lower() == "person":
                    st.write(f"**{class_id}: {class_name}** ← *Current focus*")
                else:
                    st.write(f"{class_id}: {class_name}")
            if len(COCO_CLASSES) > 20:
                st.write(f"... and {len(COCO_CLASSES) - 20} more classes")
        
        # Latest updates info
        with st.expander(" Latest Updates"):
            st.write("**August 2025 Changes:**")
            st.write("• RF-DETR Base deprecated, Medium recommended")
            st.write("• `optimize_for_inference()` for 1.5-2× speedup")
            st.write("• First-class ONNX export support")
            st.write("• Resolution must be divisible by 56")

if __name__ == "__main__":
    main() 