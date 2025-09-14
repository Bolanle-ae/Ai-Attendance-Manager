from flask import Flask, request, jsonify
from flask_cors import CORS
from flask_sqlalchemy import SQLAlchemy
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy import text
from dotenv import load_dotenv
import os

# Face recognition helpers
from face_utils import extract_face, convert_image_to_vector, validate_student_face

# Flask setup
app = Flask(__name__)
CORS(app)
load_dotenv()

# Database config

app.config["SQLALCHEMY_DATABASE_URI"] = os.getenv("DATABASE_URL")
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
db = SQLAlchemy(app)

# MODELS

class Student(db.Model):
    __tablename__ = "students"
    student_id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(50), nullable=False)
    email = db.Column(db.String(50), nullable=True)
    phone_number = db.Column(db.String(50), nullable=True)
    department = db.Column(db.String(50), nullable=False)
    face_embedding = db.Column(JSONB, nullable=False)
    passport_path = db.Column(db.String(255), nullable=True)


class Attendance(db.Model):
    __tablename__ = "attendance"
    attendance_id = db.Column(db.Integer, primary_key=True)
    class_id = db.Column(db.Integer, nullable=True)   # simplified for now
    faculty_id = db.Column(db.Integer, nullable=True)
    student_id = db.Column(db.Integer, db.ForeignKey("students.student_id"), nullable=False)
    in_time = db.Column(db.Time, nullable=False)
    out_time = db.Column(db.Time, nullable=True)

# ROUTES

@app.route("/students", methods=["GET"])
def get_students():
    students = Student.query.all()
    result = [{"id": s.student_id, "name": s.name, "email": s.email,
               "phone_number": s.phone_number, "department": s.department,
               "passport_path": s.passport_path} for s in students]
    return jsonify(result)


@app.route("/register/student", methods=["POST"])
def register_student():
    data = request.get_json()
    name = data["name"]
    email = data["email"]
    phone_number = data["phone_number"]
    department = data["department"]
    passport_path = data["passport_path"]

    # Get embedding

    face_extract = extract_face(passport_path)
    face_embedding = convert_image_to_vector(face_extract)

    student = Student(
        name=name,
        email=email,
        phone_number=phone_number,
        department=department,
        face_embedding=face_embedding.tolist(),
        passport_path=passport_path
    )
    db.session.add(student)
    db.session.commit()

    return jsonify({"message": f"Student {name} registered successfully"})


@app.route("/mark_attendance", methods=["POST"])
def mark_attendance():
    data = request.get_json()
    file_path = data["image"]

    embedding = convert_image_to_vector(file_path)
    result = validate_student_face(embedding)

    return jsonify({"result": result})


@app.route("/attendance", methods=["GET"])
def get_attendance():
    attendance = Attendance.query.all()
    result = [{"attendance_id": a.attendance_id, "student_id": a.student_id,
               "in_time": str(a.in_time), "out_time": str(a.out_time)} for a in attendance]
    return jsonify(result)

# Run server

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=3000)
