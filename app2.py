from flask import Flask, request, render_template, jsonify, url_for
import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import librosa
import scipy.signal
import soundfile as sf
import speech_recognition as sr
import datetime
import pywhatkit
import sounddevice as sd
import wavio
import sqlite3
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
# ---------------------------------- Number plate ---------------------------------# 

UPLOAD_FOLDER = "static/uploads"
PROCESSED_FOLDER = "static/processed"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(PROCESSED_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["PROCESSED_FOLDER"] = PROCESSED_FOLDER

def process_image(image_path):
    """Apply OpenCV operations (Canny Edge Detection) on the uploaded image."""
    img_ori = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if img_ori is None:
        return None
    height, width, channel = img_ori.shape
    gray= cv2.cvtColor(img_ori, cv2.COLOR_BGR2GRAY)
    structuringElement = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    imgTopHat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, structuringElement)
    imgBlackHat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, structuringElement)
    imgGrayscalePlusTopHat = cv2.add(gray, imgTopHat)
    gray = cv2.subtract(imgGrayscalePlusTopHat, imgBlackHat)
    img_blurred = cv2.GaussianBlur(gray, ksize=(5, 5), sigmaX=0)
    img_thresh = cv2.adaptiveThreshold(
        img_blurred, 
        maxValue=255.0, 
        adaptiveMethod=cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
        thresholdType=cv2.THRESH_BINARY_INV, 
        blockSize=19, 
        C=9
    )
    contours, _= cv2.findContours(
    img_thresh, 
    mode=cv2.RETR_LIST, 
    method=cv2.CHAIN_APPROX_SIMPLE
    )
    temp_result = np.zeros((height, width, channel), dtype=np.uint8)
    cv2.drawContours(temp_result, contours=contours, contourIdx=-1, color=(255, 255, 255))
    temp_result = np.zeros((height, width, channel), dtype=np.uint8)
    contours_dict = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        cv2.rectangle(temp_result, pt1=(x, y), pt2=(x+w, y+h), color=(255, 255, 255), thickness=2)
        contours_dict.append({
            'contour': contour,
            'x': x,
            'y': y,
            'w': w,
            'h': h,
            'cx': x + (w / 2),
            'cy': y + (h / 2)
        })
    MIN_AREA = 80
    MIN_WIDTH, MIN_HEIGHT = 2, 8
    MIN_RATIO, MAX_RATIO = 0.25, 1.0
    possible_contours = []
    cnt = 0
    for d in contours_dict:
        area = d['w'] * d['h']
        ratio = d['w'] / d['h']
        if area > MIN_AREA \
        and d['w'] > MIN_WIDTH and d['h'] > MIN_HEIGHT \
        and MIN_RATIO < ratio < MAX_RATIO:
            d['idx'] = cnt
            cnt += 1
            possible_contours.append(d)
    temp_result = np.zeros((height, width, channel), dtype=np.uint8)

    for d in possible_contours:
        cv2.rectangle(temp_result, pt1=(d['x'], d['y']), pt2=(d['x']+d['w'], d['y']+d['h']), color=(255, 255, 255), thickness=2)
    MAX_DIAG_MULTIPLYER = 5 # 5
    MAX_ANGLE_DIFF = 12.0 # 12.0
    MAX_AREA_DIFF = 0.5 # 0.5
    MAX_WIDTH_DIFF = 0.8
    MAX_HEIGHT_DIFF = 0.2
    MIN_N_MATCHED = 3 # 3
    def find_chars(contour_list):
        matched_result_idx = []
        for d1 in contour_list:
            matched_contours_idx = []
            for d2 in contour_list:
                if d1['idx'] == d2['idx']:
                    continue
                dx = abs(d1['cx'] - d2['cx'])
                dy = abs(d1['cy'] - d2['cy'])
                diagonal_length1 = np.sqrt(d1['w'] ** 2 + d1['h'] ** 2)
                distance = np.linalg.norm(np.array([d1['cx'], d1['cy']]) - np.array([d2['cx'], d2['cy']]))
                if dx == 0:
                    angle_diff = 90
                else:
                    angle_diff = np.degrees(np.arctan(dy / dx))
                area_diff = abs(d1['w'] * d1['h'] - d2['w'] * d2['h']) / (d1['w'] * d1['h'])
                width_diff = abs(d1['w'] - d2['w']) / d1['w']
                height_diff = abs(d1['h'] - d2['h']) / d1['h']
                if distance < diagonal_length1 * MAX_DIAG_MULTIPLYER \
                and angle_diff < MAX_ANGLE_DIFF and area_diff < MAX_AREA_DIFF \
                and width_diff < MAX_WIDTH_DIFF and height_diff < MAX_HEIGHT_DIFF:
                    matched_contours_idx.append(d2['idx'])
            # append this contour
            matched_contours_idx.append(d1['idx'])
            if len(matched_contours_idx) < MIN_N_MATCHED:
                continue
            matched_result_idx.append(matched_contours_idx)
            unmatched_contour_idx = []
            for d4 in contour_list:
                if d4['idx'] not in matched_contours_idx:
                    unmatched_contour_idx.append(d4['idx'])
            unmatched_contour = np.take(possible_contours, unmatched_contour_idx)
            recursive_contour_list = find_chars(unmatched_contour)
            for idx in recursive_contour_list:
                matched_result_idx.append(idx)
            break
        return matched_result_idx
    result_idx = find_chars(possible_contours)
    matched_result = []
    for idx_list in result_idx:
        matched_result.append(np.take(possible_contours, idx_list))
    temp_result = np.zeros((height, width, channel), dtype=np.uint8)
    for r in matched_result:
        for d in r:
            cv2.rectangle(temp_result, pt1=(d['x'], d['y']), pt2=(d['x']+d['w'], d['y']+d['h']), color=(255, 255, 255), thickness=2)
    result_idx = find_chars(possible_contours)
    matched_result = []
    for idx_list in result_idx:
        matched_result.append(np.take(possible_contours, idx_list))
    temp_result = np.zeros((height, width, channel), dtype=np.uint8)
    for r in matched_result:
        for d in r:
            #cv2.drawContours(temp_result, d['contour'], -1, (255, 255, 255))
            cv2.rectangle(img_ori, pt1=(d['x'], d['y']), pt2=(d['x']+d['w'], d['y']+d['h']), color=(0, 0, 255), thickness=2)

    PLATE_WIDTH_PADDING = 1.3 # 1.3
    PLATE_HEIGHT_PADDING = 1.5 # 1.5
    MIN_PLATE_RATIO = 3
    MAX_PLATE_RATIO = 10

    plate_imgs = []
    plate_infos = []
    for i, matched_chars in enumerate(matched_result):
        sorted_chars = sorted(matched_chars, key=lambda x: x['cx'])
        plate_cx = (sorted_chars[0]['cx'] + sorted_chars[-1]['cx']) / 2
        plate_cy = (sorted_chars[0]['cy'] + sorted_chars[-1]['cy']) / 2
        plate_width = (sorted_chars[-1]['x'] + sorted_chars[-1]['w'] - sorted_chars[0]['x']) * PLATE_WIDTH_PADDING
        sum_height = 0
        for d in sorted_chars:
            sum_height += d['h']
        plate_height = int(sum_height / len(sorted_chars) * PLATE_HEIGHT_PADDING)
        triangle_height = sorted_chars[-1]['cy'] - sorted_chars[0]['cy']
        triangle_hypotenus = np.linalg.norm(
            np.array([sorted_chars[0]['cx'], sorted_chars[0]['cy']]) - 
            np.array([sorted_chars[-1]['cx'], sorted_chars[-1]['cy']])
        )
        angle = np.degrees(np.arcsin(triangle_height / triangle_hypotenus))
        rotation_matrix = cv2.getRotationMatrix2D(center=(plate_cx, plate_cy), angle=angle, scale=1.0)
        img_rotated = cv2.warpAffine(img_thresh, M=rotation_matrix, dsize=(width, height))
        img_cropped = cv2.getRectSubPix(
            img_rotated, 
            patchSize=(int(plate_width), int(plate_height)), 
            center=(int(plate_cx), int(plate_cy))
        )
        if img_cropped.shape[1] / img_cropped.shape[0] < MIN_PLATE_RATIO or img_cropped.shape[1] / img_cropped.shape[0] < MIN_PLATE_RATIO > MAX_PLATE_RATIO:
            continue
        plate_imgs.append(img_cropped)
        plate_infos.append({
            'x': int(plate_cx - plate_width / 2),
            'y': int(plate_cy - plate_height / 2),
            'w': int(plate_width),
            'h': int(plate_height)
        })
        
    processed_path = os.path.join(PROCESSED_FOLDER, os.path.basename(image_path))
    cv2.imwrite(processed_path, img_cropped)

    return processed_path
#--------------------------------------------------------------------------------------------#


#------------------------------------Helmet-------------------------------------------------#
UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load the model
model = tf.keras.models.load_model("model.h5",compile=True)
model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
# Define class labels
CLASS_LABELS = {1: "No Helmet", 0: "Helmet"}

#--------------------------------------------------------------------------------------------#

#------------------------------Chat----------------------------------------------------------#
def get_gemini_response(question, prompt):
    model = genai.GenerativeModel("gemini-pro")
    response = model.generate_content([prompt, question])
    return response.text.strip()

def read_sql_query(sql, db):
    conn = sqlite3.connect(db)
    cur = conn.cursor()
    cur.execute(sql)
    rows = cur.fetchall()
    conn.commit()
    conn.close()
    return rows
prompt = """
You are an expert in converting English question to SQL query!
The SQL database has the name trafic2 and has the following columns - VIOLATION, PENALTY\n
\nFor example,\nExample 1- What penalty will be impose on person if he is Using Mobile While Driving,
the SQL command will be something like this SELECT PENALTY FROM RULES where VIOLATION="using mobile while driving" ;
\nExample2- Tell me if any person violated one way rule than what penalty will be imposed?,
the SQL command will be something like this SELECT PENALTY FROM RULES where VIOLATION="violating one way rule";
The values of column VIOLATION are: 'over speeding','drunk driving','jumping red light','driving without a license','using mobile while driving','not wearing a seatbelt ','not wearing a helmet','wrong lane driving','hit and run','rash & negligent driving','driving without insurance','parking violation','no pollution under control certificate','violating one-way rule','overloading','riding more than 2 Persons','minor driving a vehicle'.
\nTry to understand meaaning and find the similarity meaning of input with that of the value of VIOLATION column given.
Try to find dimilarity of input with value of column VIOLATION , if any similarity is found than use that value to construct sql command.
Use these value only for making SQL command.

also the sql code should not have ``` in beginning or end and sql word in output
"""

#---------------------------------------------------------------------------------------------#

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/number", methods=["GET","POST"])
def number_plate():
    """Render the number plate detection page."""
    return render_template("numberPlate.html")


@app.route("/upload_image", methods=["POST"])
def upload_image():
    if "image" not in request.files:
        return jsonify({"error": "No file uploaded"})

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "No selected file"})

    file_path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(file_path)

    processed_path = process_image(file_path)
    processed_url = url_for("static", filename=f'processed/{os.path.basename(processed_path)}')

    return jsonify({"processed_image": processed_url})

@app.route("/helmet_detection")
def helmet_detection():

    return render_template("helmet.html")


@app.route("/upload_helmet", methods=["POST"])
def upload_helmet():
    if "image" not in request.files:
        return jsonify({"error": "No file uploaded"})

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "No selected file"})

    # Save uploaded file
    file_path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(file_path)

    # Process image and predict
    result = predict_helmet(file_path)

    return jsonify({"prediction": result, "image_url": url_for("static", filename=f'uploads/{file.filename}')})

def predict_helmet(img_path):
    img = image.load_img(img_path, target_size=(224, 224)) 
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0  

    prediction = model.predict(img_array)
    predicted_class = np.argmax(prediction)  
    return CLASS_LABELS[predicted_class]

@app.route("/chat")
def chat():
    return render_template("chat.html")
@app.route("/ask", methods=["POST"])
def ask():
    data = request.json
    question = data.get("question", "")

    if not question:
        return jsonify({"error": "No question provided."})

    sql_query = get_gemini_response(question, prompt)
    results = read_sql_query(sql_query, "trafic2.db")

    if results:
        response_text = results[0][0]  # Assuming single-column output
    else:
        response_text = "No matching record found."

    return jsonify({"response": response_text})
#-----------------------------------Whatsapp chart -------------------------------------
def record_audio(output_audio, duration=5, sr=44100):
    """Records audio from the microphone and saves it as a WAV file."""
    audio_data = sd.rec(int(duration * sr), samplerate=sr, channels=1, dtype='int16')
    sd.wait()
    wavio.write(output_audio, audio_data, sr, sampwidth=2)

# Function to remove noise from audio
def remove_noise(input_audio, output_audio):
    """Applies Short-Time Fourier Transform (STFT) for noise reduction."""
    y, sr = librosa.load(input_audio, sr=None)
    S_full, phase = librosa.magphase(librosa.stft(y))

    noise_power = np.mean(S_full[:, :int(sr * 0.1)], axis=1)
    mask = S_full > noise_power[:, None]
    mask = mask.astype(float)
    mask = scipy.signal.medfilt(mask, kernel_size=(1, 5))

    S_clean = S_full * mask
    y_clean = librosa.istft(S_clean * phase)

    sf.write(output_audio, y_clean, sr)
    return output_audio

# Function to convert voice to text
def voice_to_text(audio_file):
    """Converts speech to text using Google Speech Recognition."""
    recognizer = sr.Recognizer()

    with sr.AudioFile(audio_file) as source:
        audio = recognizer.record(source)

    try:
        text = recognizer.recognize_google(audio)
        return text
    except sr.UnknownValueError:
        return None
    except sr.RequestError:
        return None

# Function to send WhatsApp message
def send_whatsapp_message(phone_number, message):
    """Sends a WhatsApp message using pywhatkit."""
    now = datetime.datetime.now()
    hours, minutes = now.hour, now.minute + 2  # Send after 2 minutes
    pywhatkit.sendwhatmsg(phone_number, message, hours, minutes)
@app.route('/start_recording', methods=['POST'])
def start_recording():
    """Starts recording the audio."""
    record_audio("raw_audio.wav", duration=5)
    return jsonify({"message": "Recording started"})

@app.route('/stop_recording', methods=['POST'])
def stop_recording():
    """Stops recording and processes the audio."""
    clean_audio = remove_noise("raw_audio.wav", "clean_audio.wav")
    text_message = voice_to_text(clean_audio)

    if text_message:
        return jsonify({"message": "Recording stopped", "text": text_message})
    else:
        return jsonify({"message": "Could not recognize speech"})

@app.route('/send_message', methods=['POST'])
def send_message():
    """Sends WhatsApp message."""
    data = request.json
    phone_number = data.get('phone')
    text_message = data.get('message')

    if phone_number and text_message:
        send_whatsapp_message(phone_number, text_message)
        return jsonify({"message": "Message sent successfully"})
    else:
        return jsonify({"error": "Invalid input"})
@app.route("/voice")
def voice():
    return render_template("voice.html")



if __name__ == "__main__":
    app.run(debug=True)
