"""ESRS taxonomy knowledge base used for hierarchical semantic mapping.

Each top-level key is an ESRS standard identifier (e.g. ``"ESRS E1"``).
Values contain a ``description`` string and a ``subtopics`` dict mapping
subtopic codes to their textual descriptions.
"""

from typing import Any

ESRS_KNOWLEDGE_BASE: dict[str, dict[str, Any]] = {
    "ESRS 1": {
        "description": "General requirements. Conceptual framework. Double materiality (impact & financial). Stakeholders engagement. Value chain. Reporting boundaries.",
        "subtopics": {
            "ESRS1_General": "General principles, preparing the sustainability statement",
            "ESRS1_Materiality": "Materiality assessment process (IRO assessment)",
        },
    },
    "ESRS 2": {
        "description": "General disclosures. Governance bodies. Strategy, Business Model, SBM. Impact Risk and Opportunity (IRO) management. Policies, actions, resources.",
        "subtopics": {
            "ESRS2_GOV": "Governance processes, controls, administrative bodies composition",
            "ESRS2_SBM": "Strategy, Business Model, value chain interactions",
            "ESRS2_IRO": "Management of impacts, risks and opportunities process",
            "ESRS2_MDR": "Minimum Disclosure Requirements: Policies, Actions, Metrics, Targets",
        },
    },
    "ESRS E1": {
        "description": "Climate change. GHG emissions, CO2, Methane, Scope 1, Scope 2, Scope 3. Carbon footprint, Net Zero. Energy consumption, renewable mix. Transition plan.",
        "subtopics": {
            "E1_Transition": "Transition plan, 1.5°C scenarios, decarbonization strategy",
            "E1_Energy": "Energy consumption MWh, renewable energy percentage",
            "E1_GHG": "Gross Scopes 1, 2, 3 emissions (tCO2e), removals",
            "E1_Financial": "Financial effects from physical and transition climate risks",
        },
    },
    "ESRS E2": {
        "description": "Pollution. Air, Water, Soil. NOx, SOx, PM. Microplastics. Substances of concern, SVHC. Spills.",
        "subtopics": {
            "E2_Air_Water_Soil": "Emissions to air, water, and soil",
            "E2_Substances": "Production/use of substances of concern",
            "E2_Financial": "Financial effects from pollution",
        },
    },
    "ESRS E3": {
        "description": "Water and marine resources. Water consumption, withdrawals, discharges. Water stress. Marine resources.",
        "subtopics": {
            "E3_Water_Perf": "Water consumption (m3), withdrawals, discharges",
            "E3_Marine": "Impacts on oceans, marine extraction",
            "E3_Financial": "Financial effects from water risks",
        },
    },
    "ESRS E4": {
        "description": "Biodiversity and ecosystems. Nature, Species extinction. Land-use change, deforestation. Restoration.",
        "subtopics": {
            "E4_Transition_Plan": "Transition plan for biodiversity",
            "E4_Impacts": "Impact drivers: land use, invasive species",
            "E4_Financial": "Financial effects from biodiversity loss",
        },
    },
    "ESRS E5": {
        "description": "Circular economy. Resource use. Waste management, recycling. Inflows, Outflows. Plastic packaging.",
        "subtopics": {
            "E5_Inflows_Outflows": "Resource inflows, recycled content",
            "E5_Waste": "Total waste generated, hazardous/non-hazardous",
            "E5_Financial": "Financial effects from circular economy",
        },
    },
    "ESRS S1": {
        "description": "Own workforce. Employees, HR data. Working conditions, wages. Health and safety. Gender equality, diversity. Training, skills. Child labour.",
        "subtopics": {
            "S1_Conditions": "Secure employment, working time, wages, H&S metrics",
            "S1_Equal_Opp": "Gender pay gap, diversity, inclusion",
            "S1_Training_Dev": "Training hours, skills development",
            "S1_Other_Rights": "Child labour, forced labour, human rights",
        },
    },
    "ESRS S2": {
        "description": "Workers in the value chain. Supply chain workers. Human rights due diligence. Forced labour.",
        "subtopics": {
            "S2_Policies_Actions": "Policies and actions for value chain workers",
            "S2_Metrics": "Metrics related to value chain workers",
        },
    },
    "ESRS S3": {
        "description": "Affected communities. Local population. Indigenous peoples. Land rights, resettlement.",
        "subtopics": {
            "S3_Impacts": "Economic, social, cultural rights of communities",
            "S3_Engagement": "Engagement with affected communities",
        },
    },
    "ESRS S4": {
        "description": "Consumers and end-users. Product safety, recall. Privacy, GDPR. Marketing practices.",
        "subtopics": {
            "S4_Impacts": "Privacy, personal safety, social inclusion",
            "S4_Engagement": "Engagement with consumers/end-users",
        },
    },
    "ESRS G1": {
        "description": "Business conduct. Ethics, Corporate culture. Anti-corruption, bribery, whistleblowing. Political engagement. Payment practices.",
        "subtopics": {
            "G1_Corp_Culture": "Whistleblower protection, code of conduct",
            "G1_Suppliers": "Management of relationships with suppliers, payments",
            "G1_Influence": "Political influence, lobbying",
            "G1_Tax": "Tax strategy, tax transparency",
        },
    },
}
