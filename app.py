import streamlit as st
import os
from dotenv import load_dotenv
from PIL import Image
import matplotlib.pyplot as plt
import pandas as pd
from google import genai
import re
import io

# Load API Key
load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    st.error("❌ GEMINI_API_KEY missing in .env file!")
    st.stop()

client = genai.Client(api_key=API_KEY)

# ------------------------------
# Streamlit App
# ------------------------------
st.set_page_config(page_title="AI Meal & Nutrition Suggestion Agent", layout="wide")
st.title("🍽️ AI Meal & Nutrition Suggestion Agent")

# ------------------------------
# User Inputs
# ------------------------------
col1, col2 = st.columns(2)
with col1:
    uploaded_img = st.file_uploader("Upload Meal Image", type=['jpg', 'jpeg', 'png'])
with col2:
    meal_name = st.text_input("Enter Meal Name")
    quantity = st.number_input("Quantity (grams)", min_value=1, max_value=2000, value=100)

analyze_btn = st.button("Analyze Meal")

def get_mime_type(uploaded_file):
    """Determine MIME type from file extension"""
    file_extension = uploaded_file.name.lower().split('.')[-1]
    mime_types = {
        'jpg': 'image/jpeg',
        'jpeg': 'image/jpeg',
        'png': 'image/png',
    }
    return mime_types.get(file_extension, 'image/jpeg')

def extract_nutrition_from_text(text):
    """Extract nutrition information from Gemini response using regex"""
    nutrition_data = {
        "Calories": 0, "Protein": 0, "Carbs": 0, "Fat": 0, "Fiber": 0, "Sugar": 0
    }
    
    patterns = {
        "Calories": r'calories?[:\s]*(\d+(?:\.\d+)?)',
        "Protein": r'protein[:\s]*(\d+(?:\.\d+)?)\s*g',
        "Carbs": r'carbs?(?:ohydrates?)?[:\s]*(\d+(?:\.\d+)?)\s*g',
        "Fat": r'fat[:\s]*(\d+(?:\.\d+)?)\s*g',
        "Fiber": r'fiber[:\s]*(\d+(?:\.\d+)?)\s*g',
        "Sugar": r'sugar[:\s]*(\d+(?:\.\d+)?)\s*g'
    }
    
    for nutrient, pattern in patterns.items():
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            nutrition_data[nutrient] = float(match.group(1))
    
    return nutrition_data

def get_dynamic_nutrition(meal_name, quantity=100):
    """Get dynamic nutrition data from Gemini 2.0 Flash"""
    prompt = f"""
    Analyze the nutrition information for '{meal_name}' per 100 grams. 
    Provide ONLY the following nutrients in this exact format:
    Calories: [number]
    Protein: [number]g
    Carbs: [number]g  
    Fat: [number]g
    Fiber: [number]g
    Sugar: [number]g
    
    Be accurate and realistic for common preparation methods.
    Return only the numbers in this format, no additional text.
    """
    
    try:
        response = client.models.generate_content(
            model="gemini-2.0-flash",
            contents=prompt
        )
        
        nutrition_text = response.text
        st.write("🔍 **Gemini Analysis:**")
        st.code(nutrition_text)
        
        nutrition_data = extract_nutrition_from_text(nutrition_text)
        
        # Adjust for quantity
        factor = quantity / 100
        nutrition_adj = {k: round(v * factor, 2) for k, v in nutrition_data.items()}
        
        return nutrition_adj
        
    except Exception as e:
        st.error(f"Error getting nutrition data: {e}")
        return None

def analyze_image_nutrition_direct(image, quantity=100):
    """Direct approach using proper MIME type handling"""
    prompt = """
    Analyze this food image and provide nutrition information per 100 grams.
    Provide ONLY the following nutrients in this exact format:
    Calories: [number]
    Protein: [number]g
    Carbs: [number]g  
    Fat: [number]g
    Fiber: [number]g
    Sugar: [number]g
    
    Be accurate and realistic for common preparation methods.
    Return only the numbers in this format, no additional text.
    """
    
    try:
        # Get MIME type and image bytes
        mime_type = get_mime_type(image)
        image_bytes = image.getvalue()
        
        st.write(f"📁 Processing image: {image.name} (MIME: {mime_type})")
        
        # Method 1: Using the correct content structure
        response = client.models.generate_content(
            model="gemini-2.0-flash",
            contents=[
                {
                    "parts": [
                        {"text": prompt},
                        {"inline_data": {
                            "mime_type": mime_type,
                            "data": image_bytes
                        }}
                    ]
                }
            ]
        )
        
        nutrition_text = response.text
        st.write("🔍 **Gemini Analysis:**")
        st.code(nutrition_text)
        
        nutrition_data = extract_nutrition_from_text(nutrition_text)
        
        # Adjust for quantity
        factor = quantity / 100
        nutrition_adj = {k: round(v * factor, 2) for k, v in nutrition_data.items()}
        
        return nutrition_adj, nutrition_text
        
    except Exception as e:
        st.error(f"Error with direct method: {e}")
        return None, ""

def analyze_image_nutrition_simple(image, quantity=100):
    """Simplest approach - using file upload with proper configuration"""
    try:
        # Get MIME type
        mime_type = get_mime_type(image)
        
        # Create a temporary file-like object
        from io import BytesIO
        file_like_object = BytesIO(image.getvalue())
        file_like_object.name = image.name  # Set the name for MIME type detection
        
        # Upload file with explicit MIME type
        uploaded_file = client.files.upload(
            file=file_like_object,
            config={'mime_type': mime_type}
        )
        
        prompt = """
        Analyze this food image and provide nutrition information per 100 grams.
        Provide ONLY the following nutrients in this exact format:
        Calories: [number]
        Protein: [number]g
        Carbs: [number]g  
        Fat: [number]g
        Fiber: [number]g
        Sugar: [number]g
        
        Be accurate and realistic for common preparation methods.
        Return only the numbers in this format, no additional text.
        """
        
        response = client.models.generate_content(
            model="gemini-2.0-flash",
            contents=[prompt, uploaded_file]
        )
        
        nutrition_text = response.text
        st.write("🔍 **Gemini Analysis:**")
        st.code(nutrition_text)
        
        nutrition_data = extract_nutrition_from_text(nutrition_text)
        
        # Adjust for quantity
        factor = quantity / 100
        nutrition_adj = {k: round(v * factor, 2) for k, v in nutrition_data.items()}
        
        return nutrition_adj, nutrition_text
        
    except Exception as e:
        st.error(f"Error with simple method: {e}")
        return None, ""

def analyze_image_nutrition_fallback(image, quantity=100):
    """Fallback method using different approach"""
    try:
        # Convert to PIL Image and then to bytes with known format
        pil_image = Image.open(image)
        
        # Convert to RGB if necessary (for PNG with transparency)
        if pil_image.mode in ('RGBA', 'LA', 'P'):
            pil_image = pil_image.convert('RGB')
        
        # Save to bytes with explicit format
        img_byte_arr = io.BytesIO()
        pil_image.save(img_byte_arr, format='JPEG')
        img_byte_arr = img_byte_arr.getvalue()
        
        prompt = """
        Analyze this food image and provide nutrition information per 100 grams.
        Provide ONLY the following nutrients in this exact format:
        Calories: [number]
        Protein: [number]g
        Carbs: [number]g  
        Fat: [number]g
        Fiber: [number]g
        Sugar: [number]g
        
        Be accurate and realistic for common preparation methods.
        Return only the numbers in this format, no additional text.
        """
        
        response = client.models.generate_content(
            model="gemini-2.0-flash",
            contents=[
                {
                    "parts": [
                        {"text": prompt},
                        {"inline_data": {
                            "mime_type": "image/jpeg",  # Force JPEG
                            "data": img_byte_arr
                        }}
                    ]
                }
            ]
        )
        
        nutrition_text = response.text
        st.write("🔍 **Gemini Analysis:**")
        st.code(nutrition_text)
        
        nutrition_data = extract_nutrition_from_text(nutrition_text)
        
        # Adjust for quantity
        factor = quantity / 100
        nutrition_adj = {k: round(v * factor, 2) for k, v in nutrition_data.items()}
        
        return nutrition_adj, nutrition_text
        
    except Exception as e:
        st.error(f"Error with fallback method: {e}")
        return None, ""

def get_meal_suggestions(meal_name, nutrition_data):
    """Get AI-powered meal suggestions based on nutrition analysis"""
    prompt = f"""
    Based on this meal: '{meal_name}' with nutrition:
    Calories: {nutrition_data['Calories']}
    Protein: {nutrition_data['Protein']}g
    Carbs: {nutrition_data['Carbs']}g
    Fat: {nutrition_data['Fat']}g
    Fiber: {nutrition_data['Fiber']}g
    Sugar: {nutrition_data['Sugar']}g
    
    Provide 2-3 specific suggestions to improve this meal's nutritional balance.
    Keep suggestions practical and actionable.
    """
    
    try:
        response = client.models.generate_content(
            model="gemini-2.0-flash",
            contents=prompt
        )
        return response.text
    except Exception as e:
        return f"Could not generate suggestions: {e}"

# ------------------------------
# Main Analysis
# ------------------------------
if analyze_btn:
    st.subheader("🍽️ Dynamic Nutrition Analysis")
    
    nutrition_adj = None
    meal_detected = ""
    
    # Priority: Image analysis first, then text input
    if uploaded_img is not None:
        image = Image.open(uploaded_img)
        st.image(image, caption="Uploaded Meal", use_column_width=True)
        
        # Try multiple methods in sequence
        methods = [
            ("🔄 Method 1: Direct Upload", analyze_image_nutrition_simple),
            ("🔄 Method 2: Inline Data", analyze_image_nutrition_direct),
            ("🔄 Method 3: Fallback", analyze_image_nutrition_fallback)
        ]
        
        for method_name, method_func in methods:
            if nutrition_adj is None:
                st.write(f"**{method_name}**")
                with st.spinner("Analyzing..."):
                    nutrition_adj, analysis_text = method_func(uploaded_img, quantity)
                if nutrition_adj:
                    st.success(f"✅ Success with {method_name.split(': ')[1]}")
                    break
                else:
                    st.warning(f"❌ {method_name.split(': ')[1]} failed, trying next method...")
        
        if nutrition_adj:
            # Try to extract meal name from analysis
            lines = analysis_text.split('\n')
            for line in lines:
                if 'calories' not in line.lower() and line.strip():
                    meal_detected = line.strip()
                    break
            meal_detected = meal_detected if meal_detected else "Analyzed Meal"
            st.success(f"✅ Final Analysis: {meal_detected}")
        else:
            st.error("❌ All image analysis methods failed. Please try a different image or use text input.")
            
    elif meal_name:
        with st.spinner("🔍 Analyzing meal nutrition..."):
            nutrition_adj = get_dynamic_nutrition(meal_name, quantity)
        meal_detected = meal_name
        if nutrition_adj:
            st.success(f"✅ Analyzed: {meal_name}")
        else:
            st.error("❌ Failed to analyze meal name. Please try again.")
    else:
        st.warning("⚠️ Please upload an image OR enter a meal name")
        st.stop()
    
    # Display results if we have nutrition data
    if nutrition_adj:
        # ------------------------------
        # Section 1 — Full Nutrition Values
        # ------------------------------
        st.markdown("### 📊 Nutrition Facts")
        
        # Create attractive metrics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Calories", f"{nutrition_adj['Calories']} kcal")
        with col2:
            st.metric("Protein", f"{nutrition_adj['Protein']}g")
        with col3:
            st.metric("Carbs", f"{nutrition_adj['Carbs']}g")
        with col4:
            st.metric("Fat", f"{nutrition_adj['Fat']}g")
        
        # Additional metrics
        col5, col6 = st.columns(2)
        with col5:
            st.metric("Fiber", f"{nutrition_adj['Fiber']}g")
        with col6:
            st.metric("Sugar", f"{nutrition_adj['Sugar']}g")
        
        # Detailed table
        st.markdown("#### Detailed Breakdown")
        df = pd.DataFrame.from_dict(nutrition_adj, orient='index', columns=['Value'])
        st.dataframe(df, use_container_width=True)
        
        # ------------------------------
        # Section 2 — Visualizations
        # ------------------------------
        st.markdown("### 📈 Nutrition Visualization")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Pie Chart for macros
            macros = ['Protein', 'Carbs', 'Fat']
            macro_values = [nutrition_adj['Protein'], nutrition_adj['Carbs'], nutrition_adj['Fat']]
            
            # Only show pie chart if we have macro data
            if sum(macro_values) > 0:
                fig1, ax1 = plt.subplots(figsize=(6, 6))
                colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
                wedges, texts, autotexts = ax1.pie(macro_values, labels=macros, autopct='%1.1f%%', 
                                                  startangle=90, colors=colors)
                plt.setp(autotexts, size=10, weight="bold")
                ax1.set_title('Macronutrient Distribution', fontweight='bold')
                st.pyplot(fig1)
            else:
                st.info("No macronutrient data available for visualization")
        
        with col2:
            # Bar chart for all nutrients
            nutrients = list(nutrition_adj.keys())
            values = list(nutrition_adj.values())
            
            fig2, ax2 = plt.subplots(figsize=(8, 6))
            colors = ['#FF9999', '#66B3FF', '#99FF99', '#FFD700', '#FF69B4', '#BA55D3']
            bars = ax2.bar(nutrients, values, color=colors)
            ax2.set_ylabel("Amount (g)")
            ax2.set_title("Complete Nutrient Breakdown", fontweight='bold')
            ax2.tick_params(axis='x', rotation=45)
            
            # Add value labels on bars
            for bar, value in zip(bars, values):
                height = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                        f'{value}', ha='center', va='bottom', fontweight='bold')
            
            st.pyplot(fig2)
        
        # ------------------------------
        # Section 3 — Health Evaluation & Suggestions
        # ------------------------------
        st.markdown("### 🩺 Health Evaluation & Suggestions")
        
        # Dynamic health scoring
        score = 100
        
        # Calorie evaluation
        if nutrition_adj['Calories'] > 800:
            score -= 25
        elif nutrition_adj['Calories'] > 500:
            score -= 15
        elif nutrition_adj['Calories'] < 100:
            score -= 10
        
        # Protein evaluation
        if nutrition_adj['Protein'] < 5:
            score -= 15
        elif nutrition_adj['Protein'] > 25:
            score += 10
        
        # Sugar evaluation
        if nutrition_adj['Sugar'] > 25:
            score -= 20
        elif nutrition_adj['Sugar'] > 15:
            score -= 10
        
        # Fiber evaluation
        if nutrition_adj['Fiber'] < 2:
            score -= 10
        elif nutrition_adj['Fiber'] > 5:
            score += 5
        
        # Ensure score is within bounds
        score = max(0, min(100, score))
        
        # Verdict
        if score >= 80:
            verdict = "Excellent Choice ✅"
            color = "green"
        elif score >= 60:
            verdict = "Moderately Healthy ⚠️"
            color = "orange"
        else:
            verdict = "Needs Improvement ❌"
            color = "red"
        
        # Display score
        st.markdown(f"**Health Score:** <span style='color:{color}; font-size:20px;'>{score}/100</span>", 
                   unsafe_allow_html=True)
        st.markdown(f"**Verdict:** **{verdict}**")
        
        # Get AI-powered suggestions
        with st.spinner("Getting personalized suggestions..."):
            suggestions = get_meal_suggestions(meal_detected, nutrition_adj)
        
        st.markdown("#### 💡 Improvement Suggestions")
        st.write(suggestions)

# ------------------------------
# Sidebar with Info
# ------------------------------
with st.sidebar:
    st.markdown("### ℹ️ How it works")
    st.markdown("""
    1. **Upload a food image** OR **Enter meal name**
    2. **Specify quantity** in grams
    3. **Click Analyze** to get:
       - Dynamic nutrition facts
       - Visual charts
       - Health score
       - Improvement suggestions
    
    **Powered by Gemini 2.0 Flash AI**
    """)
    
    st.markdown("### 📋 Supported Nutrients")
    st.markdown("""
    - Calories
    - Protein (g)
    - Carbs (g)
    - Fat (g) 
    - Fiber (g)
    - Sugar (g)
    """)