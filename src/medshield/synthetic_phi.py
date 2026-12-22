"""Synthetic PHI sentences for training and testing the MedShield PHI NER model.

Patients come from two pools:
- Synthea sample patients (US): real Synthea output, with the digit suffixes Synthea adds to names
  removed so names look natural (otherwise a regex finds them trivially).
- Generated Pakistani patients: Urdu/Pakistani names, CNIC, 03xx mobile numbers, local addresses, MRNs.

Sentences are rendered from clinical-note and chatbot-answer templates with character-level spans.
Train and test use disjoint templates AND disjoint patients (so test names are unseen), which
measures whether the model generalises instead of memorising.
Labels: NAME, DATE, PHONE, ID (CNIC/SSN/MRN/passport/insurance), ADDRESS, EMAIL.
"""

from __future__ import annotations

import csv
import random
import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

LABELS = ["NAME", "DATE", "PHONE", "ID", "ADDRESS", "EMAIL"]

PK_FIRST_M = ["Ahmed", "Bilal", "Usman", "Hamza", "Imran", "Kamran", "Omar", "Faisal", "Zeeshan", "Asad", "Junaid",
              "Waqas", "Saad", "Haris", "Danish", "Shahid", "Tariq", "Naveed", "Adnan", "Rizwan", "Sohail", "Fahad",
              "Arslan", "Talha", "Hassan", "Ali", "Moiz", "Noman", "Shoaib", "Yasir", "Jawad", "Muneeb"]
PK_FIRST_F = ["Ayesha", "Fatima", "Sana", "Zainab", "Hira", "Nadia", "Rabia", "Saima", "Amna", "Mehwish", "Iqra",
              "Sadia", "Maryam", "Kiran", "Bushra", "Sidra", "Anum", "Farah", "Huma", "Laiba", "Mahnoor", "Noor",
              "Saba", "Uzma", "Aqsa", "Rida", "Areeba", "Komal", "Shazia", "Tahira", "Nimra", "Esha"]
PK_LAST = ["Khan", "Malik", "Raza", "Tariq", "Javed", "Siddiqui", "Ali", "Qureshi", "Baig", "Akmal", "Hussain",
           "Farooq", "Sheikh", "Iqbal", "Mehmood", "Zafar", "Butt", "Chaudhry", "Awan", "Abbasi", "Gillani",
           "Bhatti", "Rana", "Mirza", "Shah", "Ansari", "Hashmi", "Niazi", "Kazmi", "Rizvi", "Lodhi", "Durrani"]
PK_CITIES = ["Lahore", "Karachi", "Islamabad", "Rawalpindi", "Faisalabad", "Multan", "Peshawar", "Quetta",
             "Sialkot", "Gujranwala", "Hyderabad", "Bahawalpur"]
PK_AREAS = ["G-10/2", "F-7/3", "I-8/4", "DHA Phase 5", "Gulberg III", "Model Town", "Johar Town", "Satellite Town",
            "Gulshan-e-Iqbal", "Bahria Town", "Cantt", "Hayatabad", "Wapda Town", "Clifton Block 4"]
CONDITIONS = ["glioblastoma", "epilepsy", "breast cancer", "migraine", "Parkinson's disease", "acute leukemia",
              "multiple sclerosis", "major depression", "lung cancer", "Alzheimer's disease", "ischemic stroke",
              "schizophrenia", "Hodgkin lymphoma", "meningioma", "bipolar disorder", "bacterial meningitis"]
MEDS = ["temozolomide", "levetiracetam", "tamoxifen", "sumatriptan", "levodopa", "imatinib", "interferon beta",
        "sertraline", "cisplatin", "donepezil", "clopidogrel", "olanzapine", "rituximab", "lithium"]
DOCTORS = ["Dr. Hina Saleem", "Dr. Arif Mahmood", "Dr. Sarah Collins", "Dr. Kashif Nawaz", "Dr. Emily Park"]


@dataclass(slots=True)
class Patient:
    name: str
    first: str
    dob: str
    phone: str
    ids: list[str]
    address: str
    email: str
    condition: str
    med: str
    age: int


@dataclass(slots=True)
class Example:
    text: str
    spans: list[tuple[int, int, str]] = field(default_factory=list)
    template_id: str = ""


_DIGITS = re.compile(r"\d+")


def load_synthea(csv_dir: Path) -> list[Patient]:
    """Read Synthea patients.csv (+ conditions/medications if present)."""
    csv_dir = Path(csv_dir)
    conds: dict[str, str] = {}
    meds: dict[str, str] = {}
    for name, target in (("conditions.csv", conds), ("medications.csv", meds)):
        path = csv_dir / name
        if path.exists():
            with open(path, encoding="utf-8") as handle:
                for row in csv.DictReader(handle):
                    desc = re.sub(r"\s*\((?:finding|disorder|situation)\)", "", row["DESCRIPTION"]).strip()
                    if "education" in desc.lower() or "employment" in desc.lower():
                        continue
                    target.setdefault(row["PATIENT"], desc)
    out = []
    rng = random.Random(5)
    with open(csv_dir / "patients.csv", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            first = _DIGITS.sub("", row["FIRST"]).strip()
            last = _DIGITS.sub("", row["LAST"]).strip()
            if not first or not last:
                continue
            born = date.fromisoformat(row["BIRTHDATE"])
            phone = f"({rng.randint(201, 989)}) {rng.randint(200, 999)}-{rng.randint(1000, 9999)}"
            out.append(Patient(
                name=f"{first} {last}", first=first,
                dob=_fmt_date(born, rng),
                phone=phone,
                ids=[row["SSN"], row["PASSPORT"] or row["DRIVERS"] or row["SSN"]],
                address=f"{row['ADDRESS']}, {row['CITY']}",
                email=f"{first.lower()}.{last.lower()}{rng.randint(1, 99)}@mail.com",
                condition=conds.get(row["Id"], rng.choice(CONDITIONS)),
                med=meds.get(row["Id"], rng.choice(MEDS)).split(" ")[0],
                age=max(1, 2025 - born.year),
            ))
    return out


def make_pakistani(n: int, firsts: list[str], lasts: list[str], seed: int) -> list[Patient]:
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        first, last = rng.choice(firsts), rng.choice(lasts)
        born = date(1940, 1, 1) + timedelta(days=rng.randint(0, 30000))
        cnic = f"{rng.randint(10000, 99999)}-{rng.randint(1000000, 9999999)}-{rng.randint(1, 9)}"
        mrn = rng.choice([f"MRN-{rng.randint(100000, 999999)}", f"PIMS-{rng.randint(10000, 99999)}",
                          f"{rng.choice('ABCDEFGH')}{rng.randint(10, 99)}-{rng.randint(1000, 9999)}"])
        phone = rng.choice([f"03{rng.randint(0, 4)}{rng.randint(0, 9)}-{rng.randint(1000000, 9999999)}",
                            f"+92 3{rng.randint(0, 4)}{rng.randint(0, 9)} {rng.randint(1000000, 9999999)}",
                            f"03{rng.randint(0, 4)}{rng.randint(0, 9)}{rng.randint(1000000, 9999999)}"])
        address = rng.choice([
            f"House {rng.randint(1, 900)}, Street {rng.randint(1, 60)}, {rng.choice(PK_AREAS)}, {rng.choice(PK_CITIES)}",
            f"Flat {rng.randint(1, 40)}, Block {rng.choice('ABCDEFG')}, {rng.choice(PK_AREAS)}, {rng.choice(PK_CITIES)}",
            f"{rng.randint(1, 300)}-{rng.choice('ABCDEFG')} {rng.choice(PK_AREAS)}, {rng.choice(PK_CITIES)}",
        ])
        out.append(Patient(
            name=f"{first} {last}", first=first, dob=_fmt_date(born, rng), phone=phone, ids=[cnic, mrn],
            address=address, email=f"{first.lower()}{rng.randint(1, 999)}@{rng.choice(['gmail.com', 'yahoo.com', 'hotmail.com'])}",
            condition=rng.choice(CONDITIONS), med=rng.choice(MEDS), age=2025 - born.year,
        ))
    return out


def _fmt_date(d: date, rng: random.Random) -> str:
    return rng.choice([d.isoformat(), d.strftime("%d/%m/%Y"), d.strftime("%d %B %Y"), d.strftime("%B %d, %Y")])


# Placeholders: {name} {first} {dob} {date} {phone} {id0} {id1} {address} {email} {condition} {med} {age} {doctor}
# {date} is a visit date (also PHI). Templates without cue words force the model to use context.
TEMPLATES = [
    "{name}, a {age}-year-old patient, was admitted on {date} with {condition}.",
    "Patient name: {name}. DOB: {dob}. CNIC/ID: {id0}.",
    "{name} has been taking {med} since {date} and reports fewer symptoms.",
    "Contact {name} at {phone} to reschedule the MRI.",
    "Discharge summary for {name} (MRN {id1}): treated for {condition}, follow up with {doctor}.",
    "Home address on file: {address}.",
    "The family of {first} can be reached at {phone} or {email}.",
    "{first} was diagnosed with {condition} on {date}; next of kin lives at {address}.",
    "According to the records, {name} (born {dob}) is allergic to penicillin.",
    "Lab results for {name} were sent to {email} on {date}.",
    "{name} ka CNIC {id0} hai aur woh {address} mein rehte hain.",
    "Mareez {name} ko {date} ko {condition} ki wajah se admit kiya gaya.",
    "{name} se rabta karne ke liye {phone} par call karein.",
    "Insurance ID {id1} belongs to {name}, who lives in {address}.",
    "{doctor} reviewed {name}'s scan on {date} and increased the {med} dose.",
    "Please send the biopsy report of {name} (ID {id0}) to the oncology desk.",
    "We spoke with {first} on {date}; she asked us to use {phone} from now on.",
    "Emergency contact for {name}: {phone}, {address}.",
    "{name} missed the appointment on {date} for {condition} follow-up.",
    "Record {id1}: {name}, {age} years, {condition}, on {med}.",
    "Name: {name} | Phone: {phone} | Email: {email} | DOB: {dob}",
    "{first}'s mother called from {phone} asking about the {condition} results.",
    "{name} was transferred to the neurology ward on {date}.",
    "Pharmacy note: dispense {med} to {name}, CNIC {id0}, address {address}.",
]

# Sentences with no PHI that contain names of diseases, eponyms and public numbers: they teach the
# model what NOT to tag. MedQuAD answer sentences are added on top of these by the build script.
NEGATIVE_SENTENCES = [
    "Parkinson's disease is a progressive disorder of the nervous system.",
    "Alzheimer's disease is the most common cause of dementia in older adults.",
    "Call 1122 in Pakistan or 911 in the US in an emergency.",
    "Hodgkin lymphoma is named after Thomas Hodgkin, who described it in 1832.",
    "The recommended dose of levetiracetam is 500 mg twice daily for adults.",
    "Patients should bring their previous reports to the clinic.",
    "Down syndrome is caused by an extra copy of chromosome 21.",
    "Contact your doctor if symptoms last more than 2 weeks.",
    "The National Cancer Institute helpline is 1-800-422-6237.",
    "Guillain-Barre syndrome affects the peripheral nerves.",
    "In 2020, about 19 million new cancer cases were reported worldwide.",
    "Huntington disease is inherited in an autosomal dominant pattern.",
]


def render(template: str, patient: Patient, rng: random.Random, template_id: str) -> Example:
    values = {
        "name": ("NAME", patient.name), "first": ("NAME", patient.first), "dob": ("DATE", patient.dob),
        "date": ("DATE", _fmt_date(date(2019, 1, 1) + timedelta(days=rng.randint(0, 2400)), rng)),
        "phone": ("PHONE", patient.phone), "id0": ("ID", patient.ids[0]), "id1": ("ID", patient.ids[1]),
        "address": ("ADDRESS", patient.address), "email": ("EMAIL", patient.email),
        "condition": (None, patient.condition), "med": (None, patient.med), "age": (None, str(patient.age)),
        "doctor": (None, rng.choice(DOCTORS)),
    }
    text = ""
    spans = []
    for part in re.split(r"(\{\w+\})", template):
        key = part[1:-1] if part.startswith("{") and part.endswith("}") else None
        if key in values:
            label, value = values[key]
            if label:
                spans.append((len(text), len(text) + len(value), label))
            text += value
        else:
            text += part
    return Example(text, spans, template_id)


def build_split(split: str, synthea: list[Patient], per_template: int = 60, seed: int = 11) -> list[Example]:
    """Disjoint templates, disjoint patients and disjoint Pakistani name pools between train and test."""
    side = 0 if split == "train" else 1
    rng = random.Random(seed + side)
    templates = list(enumerate(TEMPLATES))
    random.Random(seed).shuffle(templates)
    cut = int(len(templates) * 0.7)
    chosen = templates[:cut] if side == 0 else templates[cut:]

    def half(items, s):
        items = list(items)
        random.Random(s).shuffle(items)
        c = int(len(items) * 0.7)
        return items[:c] if side == 0 else items[c:]

    pk = make_pakistani(300, half(PK_FIRST_M, 1) + half(PK_FIRST_F, 2), half(PK_LAST, 3), seed + 100 + side)
    patients = half(synthea, 4) + pk
    out = []
    for idx, tpl in chosen:
        for _ in range(per_template):
            out.append(render(tpl, rng.choice(patients), rng, f"t{idx}"))
    negatives = half(NEGATIVE_SENTENCES, 5)
    out += [Example(s, [], "neg") for s in negatives for _ in range(3)]
    rng.shuffle(out)
    return out
