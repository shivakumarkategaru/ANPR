from flask import Flask, render_template, request
import os
from deeplearning import OCR

# webserver gateway interface
app = Flask(__name__)

# Use absolute path based on the current file's directory
BASE_PATH = os.path.dirname(os.path.abspath(__file__))
UPLOAD_PATH = os.path.join(BASE_PATH, 'static', 'upload')

# Ensure upload directory exists
os.makedirs(UPLOAD_PATH, exist_ok=True)


@app.route('/', methods=['POST', 'GET'])
def index():
    if request.method == 'POST':
        upload_file = request.files['image_name']
        filename = upload_file.filename
        path_save = os.path.join(UPLOAD_PATH, filename)
        upload_file.save(path_save)
        text = OCR(path_save, filename)

        return render_template('index.html', upload=True, upload_image=filename, text=text)

    return render_template('index.html', upload=False)


if __name__ == "__main__":
    # Get port from environment variable (Render sets this automatically)
    port = int(os.environ.get('PORT', 5000))
    # Bind to 0.0.0.0 to make the server publicly accessible
    app.run(host='0.0.0.0', port=port, debug=False)
