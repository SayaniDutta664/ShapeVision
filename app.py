from flask import Flask, render_template, Response, redirect, url_for
from detector import generate_frames, shape_counter, color_counter

app = Flask(__name__)

# -----------------------------
# Home Page
# -----------------------------
@app.route('/')
def index():
    return render_template('index.html')

# -----------------------------
# Live Detection Page
# -----------------------------
@app.route('/live')
def live():
    return render_template('live.html')

# -----------------------------
# Video Feed (Real-Time Stream)
# -----------------------------
@app.route('/video_feed')
def video_feed():
    """
    Streams video frames from webcam using generator function
    from detector.py with shape & color detection.
    """
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

# -----------------------------
# About Page
# -----------------------------
@app.route('/about')
def about():
    return render_template('about.html')

# -----------------------------
# Contact Page
# -----------------------------
@app.route('/contact')
def contact():
    return render_template('contact.html')

# -----------------------------
# Result Summary Page
# -----------------------------
@app.route('/result')
def result():
    """
    Displays the total detected shapes and colors.
    Pulls data directly from shape_counter and color_counter
    in detector.py.
    """
    return render_template('result.html',
                           shape_counts=shape_counter,
                           color_counts=color_counter)

# -----------------------------
# Reset Counters (Optional Feature)
# -----------------------------
@app.route('/reset')
def reset():
    """
    Optional: Resets counters if user wants to start detection fresh.
    """
    for key in shape_counter:
        shape_counter[key] = 0
    for key in color_counter:
        color_counter[key] = 0
    return redirect(url_for('live'))

# -----------------------------
# Run Flask App
# -----------------------------
if __name__ == '__main__':  # ✅ Correct Syntax
    app.run(debug=True)
