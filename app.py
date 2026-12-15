import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image
import requests
from io import BytesIO
from google import genai

from tensorflow.keras.applications.convnext import preprocess_input as convnext_preprocess
from tensorflow.keras.applications.densenet import preprocess_input as densenet_preprocess

# CUSTOM LAYERS
# -----------------------------
class LayerScale(tf.keras.layers.Layer):
    def __init__(self, init_values=1e-6, layer_scale_init_value=None, **kwargs):
        self.unused_kwargs = kwargs
        super_kwargs = {k: v for k, v in kwargs.items() if k in ["name", "dtype", "trainable"]}
        super().__init__(**super_kwargs)
        self.init_values = layer_scale_init_value if layer_scale_init_value is not None else init_values

    def build(self, input_shape):
        self.gamma = self.add_weight(
            shape=(input_shape[-1],),
            initializer=tf.keras.initializers.Constant(self.init_values),
            trainable=True,
            name="gamma",
        )

    def call(self, x):
        return x * self.gamma

    def get_config(self):
        cfg = super().get_config()
        cfg.update({
            "init_values": self.init_values,
            "layer_scale_init_value": self.init_values,
        })
        return cfg

class StochasticDepth(tf.keras.layers.Layer):
    def __init__(self, survival_probability=1.0, **kwargs):
        super().__init__(**kwargs)
        self.survival_probability = survival_probability

    def call(self, x, training=False):
        return x

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"survival_probability": self.survival_probability})
        return cfg

class ConvNeXtBlock(tf.keras.layers.Layer):
    def call(self, x):
        return x

class ConvNeXtLayerNorm(tf.keras.layers.Layer):
    def __init__(self, epsilon=1e-6, **kwargs):
        super().__init__(**kwargs)
        self.epsilon = epsilon

    def call(self, x):
        mean = tf.reduce_mean(x, axis=[1,2], keepdims=True)
        var = tf.reduce_mean(tf.square(x - mean), axis=[1,2], keepdims=True)
        return (x - mean) / tf.sqrt(var + self.epsilon)

custom_objects = {
    "LayerScale": LayerScale,
    "StochasticDepth": StochasticDepth,
    "ConvNeXtBlock": ConvNeXtBlock,
    "ConvNeXtLayerNorm": ConvNeXtLayerNorm
}
# ---------------- Models & classes ----------------
stage1_model_path = r"E:\thesis\models\stage1\ConvNeXt-Small\without_clahe\unfreeze\unfreeze_best.keras"
stage2_models = {
    "Flower": r"E:\thesis\models\stage2\Hybrid\flower\unfreeze\unfreeze_best.keras",
    "Fruit": r"E:\thesis\models\stage2\Hybrid\fruit\unfreeze\unfreeze_best.keras",
    "Medicine": r"E:\thesis\models\stage2\Hybrid\medicine\unfreeze\unfreeze_best.keras",
   
}

stage1_classes = ['Flower','Fruit','Medicine']
stage2_classes = {
    "Flower": ["hibiscus", "lotus", "marigold", "rose", "rose periwinkle","togor"],
    "Fruit": ["guava", "jackfruite", "lemon", "mango", "papaya", "wood apple"],
    "Medicine": ["bitter vine", "neem", "pathorkuci", "thankuni", "tulshi","vasaka"],
}

# IMAGE LOADING & PREPROCESSING
# -----------------------------
def load_img(image_input, img_size=(224,224)):
    if isinstance(image_input, str) and image_input.startswith("http"):
        response = requests.get(image_input)
        image = Image.open(BytesIO(response.content))
    elif hasattr(image_input, "read"):
        image = Image.open(image_input)
    else:
        image = Image.open(image_input)
    image = image.convert("RGB")
    image = image.resize(img_size)
    return image

def preprocess_for_model(image_pil, model_type="convnext"):
    arr = np.array(image_pil).astype(np.float32)
    if model_type=="convnext":
        arr = convnext_preprocess(arr)
    elif model_type=="densenet":
        arr = densenet_preprocess(arr)
    else:
        arr = arr / 255.0
    return np.expand_dims(arr,0)

def find_last_spatial_layer(model):
    """
    Returns the name of the last layer with 4D output (None, H, W, C).
    """
    for layer in reversed(model.layers):
        try:
            out_shape = layer.output_shape
        except Exception:
            continue
        if isinstance(out_shape, tuple) and len(out_shape) == 4:
            return layer.name
    return None

def gradcam_via_feature_maps(model, img_array, class_idx):
    """
    Standard Grad-CAM using a sub-model (feature_maps -> preds).
    May raise if the model graph is not a single connected functional graph.
    """
    last_name = find_last_spatial_layer(model)
    if last_name is None:
        raise ValueError("No 4D layer found for Grad-CAM")

    last_layer = model.get_layer(last_name)

    # Build small model that returns (feature_maps, predictions)
    grad_model = tf.keras.models.Model(inputs=model.inputs, outputs=[last_layer.output, model.output])

    img_tensor = tf.cast(img_array, tf.float32)
    with tf.GradientTape() as tape:
        feature_maps, preds = grad_model(img_tensor)
        if class_idx is None:
            class_idx = tf.argmax(preds[0])
        score = preds[:, class_idx]

    grads = tape.gradient(score, feature_maps)           # shape: (1, H, W, C)
    pooled_grads = tf.reduce_mean(grads, axis=(0,1,2))  # shape: (C,)

    feature_maps = feature_maps[0]                       # (H, W, C)
    heatmap = tf.reduce_sum(feature_maps * pooled_grads, axis=-1)  # (H, W)
    heatmap = tf.maximum(heatmap, 0)
    heatmap = heatmap / (tf.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()

def gradcam_fallback_input_grad(model, img_array, class_idx):
    """
    Fallback saliency: gradient of class score w.r.t. the input pixels.
    Produces a single-channel saliency map (H,W) that we normalize and return.
    This always works because the input is connected to model.
    """
    img_tensor = tf.cast(img_array, tf.float32)
    img_tensor = tf.Variable(img_tensor)  # make watchable

    with tf.GradientTape() as tape:
        tape.watch(img_tensor)
        preds = model(img_tensor, training=False)
        if class_idx is None:
            class_idx = tf.argmax(preds[0])
        score = preds[:, class_idx]

    grads = tape.gradient(score, img_tensor)  # shape (1, H, W, C)
    grads = grads[0]                          # (H, W, C)

    # Aggregate channel-wise absolute gradients into a single heatmap
    heatmap = tf.reduce_mean(tf.abs(grads), axis=-1)  # (H, W)
    heatmap = heatmap / (tf.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()

def get_gradcam(model, img_array, class_idx=None):
    """
    Robust wrapper: try standard Grad-CAM first; if it fails, use input-grad fallback.
    Returns a (H, W) float32 heatmap normalized to [0,1], or None if everything fails.
    """
    # 1) Try feature-map Grad-CAM
    try:
        return gradcam_via_feature_maps(model, img_array, class_idx)
    except Exception as e:
        # common failures: ValueError: Graph disconnected...
        # fallback to input-gradient saliency (always defined)
        try:
            return gradcam_fallback_input_grad(model, img_array, class_idx)
        except Exception as e2:
            # if even fallback fails, return None
            print("Grad-CAM both methods failed:", e, e2)
            return None

def overlay_gradcam(img_pil, heatmap, alpha=0.4):
    # """
    # Overlay a (H,W) heatmap (values 0..1) on a PIL image and return PIL image.
    # If heatmap is None, returns original image.
    # """
   
    if heatmap is None:
        return img_pil
    img = np.array(img_pil)
    # Resize heatmap to match image dimensions
    heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
    
    # Convert to color map
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    
    # Overlay
    superimposed_img = cv2.addWeighted(img, 1 - alpha, heatmap, alpha, 0)
    return Image.fromarray(superimposed_img)


# =========================================================
# PREDICTION + GRAD-CAM (updated and fixed)
# =========================================================
def prediction_with_gradcam(image_pil):

    # --------------- Stage 1 (ConvNeXt) ---------------
    image_input_s1 = preprocess_for_model(image_pil, "convnext")
    s1_model = tf.keras.models.load_model(stage1_model_path, custom_objects=custom_objects)

    s1_pred = s1_model.predict(image_input_s1)
    s1_idx = np.argmax(s1_pred)
    s1_class = stage1_classes[s1_idx]

    # Stage 1 Grad-CAM
    s1_heatmap = get_gradcam(s1_model, image_input_s1, s1_idx)
    s1_gradcam_img = overlay_gradcam(image_pil, s1_heatmap)

    # --------------- Stage 2 (DenseNet or other) ---------------
    s2_model_path = stage2_models[s1_class]
    image_input_s2 = preprocess_for_model(image_pil, "densenet")
    s2_model = tf.keras.models.load_model(s2_model_path, custom_objects=custom_objects)

    s2_pred = s2_model.predict(image_input_s2)
    s2_idx = np.argmax(s2_pred)
    s2_class = stage2_classes[s1_class][s2_idx]

    # Stage 2 Grad-CAM
    s2_heatmap = get_gradcam(s2_model, image_input_s2, s2_idx)
    s2_gradcam_img = overlay_gradcam(image_pil, s2_heatmap)

    # Return everything
    return {
        "stage_1": {
            "class": s1_class,
            "confidence": float(s1_pred[0][s1_idx]),
            "gradcam": s1_gradcam_img
        },
        "stage_2": {
            "class": s2_class,
            "confidence": float(s2_pred[0][s2_idx]),
            "gradcam": s2_gradcam_img
        }
    }
# GEMINI DESCRIPTION

def generate_description(main_class, sub_class, api_key):
    client = genai.Client(api_key=api_key)
    prompt_text = (
        f"You are a friendly expert guide for Bangladeshi flora, specializing in leaf identification. "
        f"Write a short, engaging profile for the: '{sub_class}' (Family: {main_class}).\n\n"
        f"Strictly follow this structure and keep it under 150 words total:\n"
        f"1. **Intro:** One catchy sentence introducing the leaf.\n"
        f"2. **👀 Appearance:** One concise sentence describing distinct features for classification (e.g., shape, margin, venation).\n"
        f"3. **🏠 Habitat:** Where the plant that bears it typically grows (1 sentence).\n"
        f"4. **🌿 Uses:** What the leaf is commonly used for in the region (1 sentence).\n"
        f"4. **🍎 Benefits:** Uses and benefit of that plant.(1 sentence).\n"
        f"5. **👩‍🌾 Plant Maintenance:** How to take care of that plant.(1 sentence).\n"
        f"5. **🌟 Fun Fact:** One surprising or cool fact about this specific leaf or the plant it comes from.\n\n"

        f"Use simple and easier language suitable for a general audience. Use emojis."
    )
    
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt_text
    )
    return response.text

# -----------------------------
# STREAMLIT UI
# -----------------------------
st.set_page_config(
    page_title="Classification of Local Plant Species of Bangladesh",
    page_icon="🌿",
    # layout="centered" 
    layout="wide"
)

# -----------------------------
# SESSION STATE INIT
# -----------------------------
if "page" not in st.session_state:
    st.session_state.page = "input"

if "result" not in st.session_state:
    st.session_state.result = None

# -----------------------------
# PAGE 1: INPUT
# -----------------------------
if st.session_state.page == "input":

    st.title("🌿 Classification of Local Plant Species of Bangladesh 🌿")

    st.markdown("""
    This system identifies **Bangladeshi Local Plant Species**
    using a **two-stage deep learning pipeline**
    with **visual explanations (Grad-CAM)**.
    """)

    api_key = st.text_input("🔑 Enter Gemini API Key", type="password")
    uploaded = st.file_uploader(
        "📤 Upload an leaf image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded:
        st.image(uploaded, caption="Input Image", width=300)

    if uploaded and api_key:
        if st.button("🌳Run Classification", use_container_width=True):

            pil_image = Image.open(uploaded).convert("RGB")
            pil_image = pil_image.resize((224, 224))

            with st.spinner("Analyzing image..."):
                result = prediction_with_gradcam(pil_image)

                result["description"] = generate_description(
                    result["stage_1"]["class"],
                    result["stage_2"]["class"],
                    api_key
                )

            st.session_state.result = result
            st.session_state.page = "result"
            st.rerun()

# -----------------------------
# PAGE 2: RESULTS (SIDE-BY-SIDE + CENTER DESCRIPTION)
# -----------------------------
elif st.session_state.page == "result":

    result = st.session_state.result

    st.title("🔍 Classification Results")

    # =============================
    # ROW 1: STAGE RESULTS (TEXT)
    # =============================
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("🍁Stage 1: Main Class")
        st.write(
            f"**Class:** `{result['stage_1']['class']}`  \n"
            f"**Confidence:** `{result['stage_1']['confidence']:.3f}`"
        )

    with col2:
        st.markdown("🍁Stage 2: Sub-Class")
        st.write(
            f"**Class:** `{result['stage_2']['class']}`  \n"
            f"**Confidence:** `{result['stage_2']['confidence']:.3f}`"
        )

    st.markdown("---")

    # =============================
    # ROW 2: GRAD-CAM VISUALS
    # =============================
    col3, col4 = st.columns(2)

    with col3:
        st.image(
            result["stage_1"]["gradcam"],
            caption="Stage 1 Grad-CAM",
            use_container_width=True
        )

    with col4:
        st.image(
            result["stage_2"]["gradcam"],
            caption="Stage 2 Grad-CAM",
            use_container_width=True
        )

    st.markdown("---")

    # =============================
    # ROW 3: DESCRIPTION (CENTERED, FULL WIDTH)
    # =============================
    st.markdown("🍂Gemini Description")
    st.markdown(
        f"<div style='text-align: justify; max-width: 800px; margin: auto;'>"
        f"{result['description']}"
        f"</div>",
        unsafe_allow_html=True
    )

    st.markdown("---")

    # =============================
    # NAVIGATION
    # =============================
    if st.button("⬅️ Analyze Another Leaf Image", use_container_width=True):
        st.session_state.page = "input"
        st.session_state.result = None
        st.rerun()
     