from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pickle
import uuid

# ===============================
# Load NLP Model & Vectorizer
# ===============================
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

app = FastAPI(title="AI Grievance Redressal System")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ===============================
# In-memory DB (Single Source)
# ===============================
grievances = {}

# ===============================
# Schemas
# ===============================
class Grievance(BaseModel):
    name: str
    complaint: str

class Update(BaseModel):
    ticket: str
    status: str

# ===============================
# Submit Grievance (AI Classified)
# ===============================
@app.post("/submit")
def submit(g: Grievance):
    ticket = str(uuid.uuid4())[:8]

    dept = model.predict(
        vectorizer.transform([g.complaint])
    )[0]

    grievances[ticket] = {
        "ticket": ticket,
        "name": g.name,
        "complaint": g.complaint,
        "department": dept,
        "status": "Pending"
    }

    return grievances[ticket]

# ===============================
# Check Status
# ===============================
@app.get("/status/{ticket}")
def status(ticket: str):
    if ticket in grievances:
        return grievances[ticket]
    return {"error": "Invalid Ticket"}

# ===============================
# Admin - View All
# ===============================
@app.get("/admin/all")
def admin_all():
    return list(grievances.values())

# ===============================
# ✅ NEW: Filter by Department
# ===============================
@app.get("/admin/filter/{department}")
def filter_department(department: str):
    filtered = [
        g for g in grievances.values()
        if g["department"].lower() == department.lower()
    ]
    return filtered

# ===============================
# ✅ NEW: Get All Departments
# ===============================
@app.get("/admin/departments")
def get_departments():
    depts = set()
    for g in grievances.values():
        depts.add(g["department"])
    return list(depts)

# ===============================
# Update Status
# ===============================
@app.post("/admin/update")
def admin_update(u: Update):
    if u.ticket in grievances:
        grievances[u.ticket]["status"] = u.status
        return {"message": "Status updated successfully"}
    return {"error": "Invalid Ticket"}
