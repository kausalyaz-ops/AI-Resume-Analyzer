from __future__ import annotations

from typing import Any


DOCUMENTS: list[dict[str, Any]] = [
    {
        "id": "D01",
        "department": "People",
        "year": 2025,
        "text": "Annual leave entitlement: full-time employees receive 18 paid annual leave days per calendar year.",
    },
    {
        "id": "D02",
        "department": "People",
        "year": 2025,
        "text": "Sick leave entitlement: employees receive 10 paid sick leave days each calendar year.",
    },
    {
        "id": "D03",
        "department": "People",
        "year": 2025,
        "text": "Parental leave: an eligible parent may take 16 weeks of paid parental leave after the birth or adoption of a child.",
    },
    {
        "id": "D04",
        "department": "Finance",
        "year": 2025,
        "text": "Expense claims: submit itemized receipts to Finance within 30 calendar days of the purchase.",
    },
    {
        "id": "D05",
        "department": "IT",
        "year": 2025,
        "text": "Password security: workforce account passwords must be changed every 90 days.",
    },
    {
        "id": "D06",
        "department": "Sales",
        "year": 2025,
        "text": "Customer refunds: customers may request a refund within 30 days of delivery.",
    },
    {
        "id": "D07",
        "department": "People",
        "year": 2025,
        "text": "New-child bonding benefit: eligible employees can take 16 paid weeks following a new child's arrival through birth or adoption.",
    },
    {
        "id": "D08",
        "department": "IT",
        "year": 2025,
        "text": "Lost equipment: report a missing company laptop to the IT service desk immediately so it can be secured.",
    },
    {
        "id": "D09",
        "department": "Finance",
        "year": 2025,
        "text": "Business purchase reimbursement: employees must file an expense claim with itemized proof no later than 30 days after purchase.",
    },
    {
        "id": "D10",
        "department": "Sales",
        "year": 2025,
        "text": "Return eligibility: a customer has 30 days from delivery to ask for a refund.",
    },
    {
        "id": "D11",
        "department": "Operations",
        "year": 2025,
        "text": "Fire response: activate the nearest fire alarm, leave by the marked evacuation route, and call emergency services from a safe location.",
    },
    {
        "id": "D12",
        "department": "Payroll",
        "year": 2025,
        "text": "Payday timing: direct deposit reaches employees within two business days after the payroll period closes.",
    },
    {
        "id": "D13",
        "department": "People",
        "year": 2022,
        "text": "ARCHIVED 2022 annual leave entitlement: employees received 20 paid annual leave days per calendar year. Superseded by the 2025 policy.",
    },
]

_FILLER_TEMPLATES = [
    ("Facilities", "Office access requests should be submitted through the facilities portal before the requested visit."),
    ("IT", "Contact the service desk for approved software installation and equipment troubleshooting."),
    ("Finance", "Department budgets are reviewed quarterly and reconciled against approved purchase orders."),
    ("People", "Managers should document role changes and submit them through the employee information system."),
    ("Operations", "The operations team publishes weekly site schedules and updates them when conditions change."),
    ("Sales", "Customer account notes should be recorded in the approved customer relationship system."),
    ("Security", "Visitors must sign in at reception and display their temporary identification while on site."),
    ("Payroll", "Employees should review their pay statements and report discrepancies to the payroll team."),
    ("Facilities", "Shared meeting rooms should be left tidy and released promptly when bookings end."),
    ("IT", "Company devices should use approved endpoint protection and receive scheduled security updates."),
    ("Finance", "Invoices require a valid cost center and manager approval before payment processing."),
    ("Operations", "Equipment inspections are recorded in the maintenance log at the end of each shift."),
]


def build_documents() -> list[dict[str, Any]]:
    documents = [document.copy() for document in DOCUMENTS]
    for index in range(47):
        department, text = _FILLER_TEMPLATES[index % len(_FILLER_TEMPLATES)]
        documents.append(
            {
                "id": f"F{index + 1:02}",
                "department": department,
                "year": 2023 + index % 3,
                "text": text,
            }
        )
    return documents


QUESTIONS: list[dict[str, Any]] = [
    {
        "id": "Q01",
        "kind": "exact-term",
        "question": "What is the annual leave entitlement?",
        "answer_id": "D01",
        "rewrites": [
            "How many annual leave days are entitled to employees?",
            "What is the annual leave allowance per calendar year?",
            "State the paid annual leave entitlement for a year.",
        ],
    },
    {
        "id": "Q02",
        "kind": "exact-term",
        "question": "How many sick leave days are provided?",
        "answer_id": "D02",
        "rewrites": [
            "What is the sick leave day entitlement?",
            "How many paid sick days does an employee get yearly?",
            "State the annual sick leave allowance.",
        ],
    },
    {
        "id": "Q03",
        "kind": "exact-term",
        "question": "What is the parental leave duration?",
        "answer_id": "D03",
        "rewrites": [
            "How long is paid parental leave?",
            "How many weeks of parental leave are available?",
            "State the parental leave duration after birth or adoption.",
        ],
    },
    {
        "id": "Q04",
        "kind": "exact-term",
        "question": "What is the expense receipt submission deadline?",
        "answer_id": "D04",
        "rewrites": [
            "When must expense receipts be submitted?",
            "What is the deadline for filing an expense claim?",
            "How many days do employees have to submit purchase receipts?",
        ],
    },
    {
        "id": "Q05",
        "kind": "exact-term",
        "question": "How often must passwords be changed?",
        "answer_id": "D05",
        "rewrites": [
            "What is the password change interval?",
            "How many days between required password changes?",
            "State the account password rotation period.",
        ],
    },
    {
        "id": "Q06",
        "kind": "exact-term",
        "question": "What is the customer refund window?",
        "answer_id": "D06",
        "rewrites": [
            "How long is the customer refund period?",
            "Within how many days can customers request a refund?",
            "State the refund request deadline after delivery.",
        ],
    },
    {
        "id": "Q07",
        "kind": "meaning-based",
        "question": "How much time away can a parent take after welcoming a child?",
        "answer_id": "D07",
        "rewrites": [
            "How many paid weeks off can a parent take after a baby arrives?",
            "What bonding time is offered after a child joins the family?",
            "How long can staff take off to care for a new child?",
        ],
    },
    {
        "id": "Q08",
        "kind": "meaning-based",
        "question": "What should a worker do if their work computer goes missing?",
        "answer_id": "D08",
        "rewrites": [
            "Who should be told when a company laptop is lost?",
            "What action is required if an employee cannot find their work device?",
            "How should missing company equipment be reported?",
        ],
    },
    {
        "id": "Q09",
        "kind": "meaning-based",
        "question": "By when must staff ask to be paid back for a work purchase?",
        "answer_id": "D09",
        "rewrites": [
            "What is the deadline to claim money back for a business expense?",
            "How soon after buying something for work should I file for reimbursement?",
            "When must employees submit proof for a purchase repayment?",
        ],
    },
    {
        "id": "Q10",
        "kind": "meaning-based",
        "question": "How long can a buyer wait to send an item back for their money?",
        "answer_id": "D10",
        "rewrites": [
            "How many days does a buyer have to return a delivered order for a refund?",
            "What is the time limit for a customer to get their money back?",
            "Until when may a customer ask to reverse a purchase?",
        ],
    },
    {
        "id": "Q11",
        "kind": "meaning-based",
        "question": "What actions should people take when a building catches fire?",
        "answer_id": "D11",
        "rewrites": [
            "What is the emergency procedure when there is a fire at the site?",
            "How should staff respond to smoke or flames in the workplace?",
            "What steps should be taken to escape a workplace fire safely?",
        ],
    },
    {
        "id": "Q12",
        "kind": "meaning-based",
        "question": "How soon after a pay period ends will wages appear in the bank?",
        "answer_id": "D12",
        "rewrites": [
            "When does direct deposit arrive after the payroll cycle closes?",
            "How many working days until salary is deposited after payroll closes?",
            "What is the pay processing delay after a pay period ends?",
        ],
    },
]


def filtered_documents(
    documents: list[dict[str, Any]],
    department: str | None = None,
    min_year: int | None = None,
) -> list[dict[str, Any]]:
    return [
        document
        for document in documents
        if (department is None or document["department"] == department)
        and (min_year is None or document["year"] >= min_year)
    ]
