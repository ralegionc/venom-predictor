"""
venom_predictor/data/taxonomy.py
Central definition of all toxin mechanism labels, their metadata,
UniProt keyword mappings, and drug discovery relevance.
"""
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class ToxinMechanism:
    id: int
    name: str
    display_name: str
    uniprot_keywords: List[str]
    go_terms: List[str]
    drug_examples: List[str]
    target_systems: List[str]
    description: str
    conoserver_superfamily: Optional[str] = None


TOXIN_MECHANISMS = [
    ToxinMechanism(id=0,  name="ion_channel_blocker",      display_name="Ion Channel Blocker",
        uniprot_keywords=["KW-0872","KW-0528"], go_terms=["GO:0008200","GO:0099106"],
        drug_examples=["Ziconotide (Prialt)","Saxitoxin analogs"],
        target_systems=["voltage-gated Na+","voltage-gated K+","voltage-gated Ca2+","acid-sensing"],
        description="Peptides that block ion channel pores or gate function. Ziconotide (omega-conotoxin MVIIA) blocks N-type Ca2+ channels — FDA approved for pain."),
    ToxinMechanism(id=1,  name="phospholipase",            display_name="Phospholipase A2",
        uniprot_keywords=["KW-0560"], go_terms=["GO:0004623","GO:0047498"],
        drug_examples=["Varespladib (PLA2 inhibitor, antivenin adjunct)"],
        target_systems=["membrane phospholipids","arachidonic acid pathway"],
        description="Enzymes that hydrolyze phospholipids. Group I/II/III PLA2s are abundant venom components."),
    ToxinMechanism(id=2,  name="metalloprotease",          display_name="Snake Venom Metalloprotease (SVMP)",
        uniprot_keywords=["KW-0482","KW-0319"], go_terms=["GO:0004222","GO:0008270"],
        drug_examples=["Eptifibatide (Integrilin)","Tirofiban"],
        target_systems=["extracellular matrix","coagulation factors","platelet receptors"],
        description="Zinc-dependent proteases (P-I to P-III classes). Cause hemorrhage by degrading basement membranes."),
    ToxinMechanism(id=3,  name="serine_protease",          display_name="Serine Protease",
        uniprot_keywords=["KW-0720","KW-0177"], go_terms=["GO:0004252","GO:0008233"],
        drug_examples=["Ancrod (defibrinogenating agent)","Batroxobin (Defibrase)"],
        target_systems=["fibrinogen","prothrombin","kallikrein-kinin"],
        description="Thrombin-like enzymes and kallikrein-related enzymes in venom."),
    ToxinMechanism(id=4,  name="three_finger_toxin",       display_name="Three-Finger Toxin (3FTx)",
        uniprot_keywords=["KW-0800","KW-0528"], go_terms=["GO:0030550","GO:0099106"],
        drug_examples=["alpha-bungarotoxin (research tool)","Candoxin analogs"],
        target_systems=["nicotinic acetylcholine receptor","muscarinic receptor","L1CAM"],
        description="Non-enzymatic ~7 kDa proteins with three beta-strand loops. Elapid-exclusive."),
    ToxinMechanism(id=5,  name="conotoxin",                display_name="Conotoxin",
        uniprot_keywords=["KW-0163"], go_terms=["GO:0099106","GO:0008200"],
        drug_examples=["Ziconotide/Prialt (omega-MVIIA)","Leconotide (omega-CVID)"],
        target_systems=["nAChR","VGCC","VGSC","VGKC","NMDA-R"],
        description="Small (~10-30 aa) disulfide-rich peptides from cone snails.",
        conoserver_superfamily="multiple"),
    ToxinMechanism(id=6,  name="dendrotoxin",              display_name="Dendrotoxin / Kunitz-type",
        uniprot_keywords=["KW-0238"], go_terms=["GO:0008200","GO:0030550"],
        drug_examples=["Dendrotoxin-based Kv1 research probes"],
        target_systems=["voltage-gated K+ channels (Kv1.1, Kv1.2, Kv1.6)"],
        description="Mamba venom Kunitz-domain proteins that block Kv channels."),
    ToxinMechanism(id=7,  name="cytotoxin",                display_name="Cytotoxin / Cardiotoxin",
        uniprot_keywords=["KW-0800"], go_terms=["GO:0019835","GO:0044162"],
        drug_examples=["Cytotoxin-3 (antitumor research)"],
        target_systems=["plasma membrane","mitochondria","phosphatidylserine"],
        description="Three-finger fold proteins that insert into membranes causing depolarization."),
    ToxinMechanism(id=8,  name="neurotoxin_presynaptic",   display_name="Presynaptic Neurotoxin",
        uniprot_keywords=["KW-0528","KW-0560"], go_terms=["GO:0099519","GO:0004623"],
        drug_examples=["beta-bungarotoxin analogs (research)"],
        target_systems=["synaptic vesicle release machinery","phospholipid membranes at synapse"],
        description="PLA2-based toxins causing irreversible depletion of synaptic vesicles."),
    ToxinMechanism(id=9,  name="neurotoxin_postsynaptic",  display_name="Postsynaptic Neurotoxin",
        uniprot_keywords=["KW-0528","KW-0872"], go_terms=["GO:0030550","GO:0099106"],
        drug_examples=["alpha-bungarotoxin (lab tool)","Epibatidine analogs"],
        target_systems=["nAChR alpha1 (muscle)","nAChR alpha7 (neuronal)"],
        description="Competitive antagonists of nAChR at the neuromuscular junction."),
    ToxinMechanism(id=10, name="hemotoxin",                display_name="Hemotoxin / Hemolysin",
        uniprot_keywords=["KW-0379"], go_terms=["GO:0097553","GO:0044162"],
        drug_examples=["Draculin (anticoagulant research)"],
        target_systems=["erythrocytes","coagulation cascade","complement"],
        description="Toxins that destroy red blood cells or disrupt coagulation."),
    ToxinMechanism(id=11, name="myotoxin",                 display_name="Myotoxin",
        uniprot_keywords=["KW-0800"], go_terms=["GO:0044162","GO:0019835"],
        drug_examples=["Crotamine analogs (drug delivery vectors)"],
        target_systems=["skeletal muscle sarcolemma","T-tubules","VGSC Nav1.4"],
        description="Small cationic peptides causing skeletal muscle necrosis."),
    ToxinMechanism(id=12, name="antimicrobial_peptide",    display_name="Antimicrobial Peptide (AMP)",
        uniprot_keywords=["KW-0929"], go_terms=["GO:0042742","GO:0050830"],
        drug_examples=["Dermaseptin analogs","Magainin (pexiganan)"],
        target_systems=["bacterial membranes","fungal membranes"],
        description="Cationic amphipathic peptides from frog/toad skin and venom glands."),
    ToxinMechanism(id=13, name="lectin",                   display_name="C-type Lectin / Snaclec",
        uniprot_keywords=["KW-0430"], go_terms=["GO:0030246","GO:0007596"],
        drug_examples=["Convulxin-based platelet research tools"],
        target_systems=["platelet GPIb","platelet GPVI","von Willebrand factor"],
        description="Snake venom C-type lectins modulating platelet aggregation."),
    ToxinMechanism(id=14, name="hyaluronidase",            display_name="Hyaluronidase (Spreading Factor)",
        uniprot_keywords=["KW-0379"], go_terms=["GO:0004415"],
        drug_examples=["Hylenex (same enzyme class)"],
        target_systems=["hyaluronic acid","extracellular matrix"],
        description="Enzymes that degrade hyaluronan, facilitating spread of other toxins."),
    ToxinMechanism(id=15, name="natriuretic_peptide",      display_name="Natriuretic Peptide",
        uniprot_keywords=["KW-0800"], go_terms=["GO:0001996","GO:0002027"],
        drug_examples=["Nesiritide (BNP analog)","Cenderitide (chimeric CNP/DNP)"],
        target_systems=["NPR-A","NPR-B","NPR-C","vasculature"],
        description="Snake venom natriuretic peptides (DNP from Dendroaspis). Cenderitide in clinical development."),
    ToxinMechanism(id=16, name="bradykinin_potentiating",  display_name="Bradykinin-Potentiating Peptide (BPP)",
        uniprot_keywords=["KW-0800"], go_terms=["GO:0004175","GO:0002003"],
        drug_examples=["Captopril (Capoten)","Enalapril","Lisinopril"],
        target_systems=["angiotensin-converting enzyme (ACE)","endopeptidase 24.11"],
        description="BPPs from Bothrops jararaca led directly to Captopril (1981), the first ACE inhibitor."),
]

LABEL_NAMES:   List[str] = [m.name for m in TOXIN_MECHANISMS]
LABEL_DISPLAY: List[str] = [m.display_name for m in TOXIN_MECHANISMS]
NUM_LABELS:    int = len(TOXIN_MECHANISMS)

NAME_TO_ID     = {m.name: m.id for m in TOXIN_MECHANISMS}
ID_TO_MECHANISM = {m.id: m for m in TOXIN_MECHANISMS}

UNIPROT_KW_TO_LABELS: dict = {}
for mech in TOXIN_MECHANISMS:
    for kw in mech.uniprot_keywords:
        UNIPROT_KW_TO_LABELS.setdefault(kw, []).append(mech.id)
