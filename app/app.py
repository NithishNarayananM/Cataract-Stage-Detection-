import os
from flask import Flask, render_template, request, redirect, url_for, send_from_directory
from werkzeug.utils import secure_filename
from src.predict import predict_image, generate_heatmap

# Flask app setup
app = Flask(__name__)

# Folder for uploads
UPLOAD_FOLDER = os.path.join(os.getcwd(), "uploads")
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER


# Route to serve uploaded files
@app.route("/uploads/<filename>")
def uploaded_file(filename):
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)


# Home route
@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        if "file" not in request.files:
            return redirect(request.url)

        file = request.files["file"]

        if file.filename == "":
            return redirect(request.url)

        if file:
            filename = secure_filename(file.filename)
            file_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
            file.save(file_path)

            # Prediction
            prediction = predict_image(file_path)

            # Generate heatmap
            heatmap_filename = f"heatmap_{filename}"
            heatmap_path = os.path.join(app.config["UPLOAD_FOLDER"], heatmap_filename)
            generate_heatmap(file_path, heatmap_path)

            return render_template(
                "index.html",
                prediction=prediction,
                uploaded_image=filename,
                heatmap_image=heatmap_filename,
            )

    return render_template("index.html", prediction=None)


if __name__ == "__main__":
    app.run(debug=True)
