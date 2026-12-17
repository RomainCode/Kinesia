from pathlib import Path
from lsfb_dataset import Downloader
import pandas as pd
import requests

# ==================================================
# PARAMÈTRES À MODIFIER
# ==================================================

MOTS = [
    "BONJOUR",
    "MERCI",
    "AVOIR",
    "OUI",
    "NON",
    "REGARDER",
    "BIEN",
    "VOIR",
    "COMPRENDRE",
    "DONNER",
    "POURQUOI",
    "APPELER"
]

MAX_VIDEOS_PAR_MOT = 200

DOSSIER = Path(__file__).resolve().parent / "dataset_LSFB"

# Adresse du dossier distant contenant les MP4.
# À renseigner après vérification du serveur LSFB.
URL_VIDEOS = "https://lsfb.info.unamur.be/static/datasets/lsfb_v2/isol/videos"
# ==================================================
# RÉCUPÉRATION DES ANNOTATIONS
# ==================================================

DOSSIER.mkdir(parents=True, exist_ok=True)

csv_path = DOSSIER / "instances.csv"

if not csv_path.exists():

    downloader = Downloader(
        dataset="isol",
        destination=str(DOSSIER),
        include_videos=False,
        include_cleaned_poses=False,
        include_raw_poses=False,
        skip_existing_files=True
    )

    downloader.download()

# ==================================================
# LECTURE DES ANNOTATIONS
# ==================================================

df = pd.read_csv(csv_path)

df["sign"] = df["sign"].astype(str).str.strip().str.upper()

print(f"Nombre total de vidéos : {len(df)}")
print(f"Nombre de signes différents : {df['sign'].nunique()}")

# ==================================================
# SÉLECTION DES VIDÉOS
# ==================================================

selections = []

for mot in MOTS:

    mot = mot.upper()

    disponibles = df[df["sign"] == mot]

    nombre = min(len(disponibles), MAX_VIDEOS_PAR_MOT)

    print(f"\n{mot} : {len(disponibles)} vidéos disponibles")

    if nombre == 0:
        continue

    selection = disponibles.sample(
        n=nombre,
        random_state=42
    )

    selections.append(selection)

if not selections:
    raise SystemExit("Aucun signe correspondant trouvé.")

selection_finale = pd.concat(selections, ignore_index=True)

selection_finale.to_csv(
    DOSSIER / "selection.csv",
    index=False
)

print(f"\nTotal sélectionné : {len(selection_finale)} vidéos")

# ==================================================
# TÉLÉCHARGEMENT DES VIDÉOS
# ==================================================

if not URL_VIDEOS:
    raise SystemExit(
        "Sélection terminée. Renseigner URL_VIDEOS "
        "pour lancer le téléchargement des MP4."
    )

session = requests.Session()

for i, ligne in selection_finale.iterrows():

    mot = ligne["sign"]
    identifiant = str(ligne["id"])

    dossier_mot = DOSSIER / "videos" / mot
    dossier_mot.mkdir(parents=True, exist_ok=True)

    fichier = dossier_mot / f"{identifiant}.mp4"
    temporaire = fichier.with_suffix(".part")

    if fichier.exists():
        print(f"Déjà téléchargé : {fichier.name}")
        continue

    url = f"{URL_VIDEOS.rstrip('/')}/{identifiant}.mp4"

    try:

        with session.get(url, stream=True, timeout=60) as response:

            response.raise_for_status()

            if "text/html" in response.headers.get("Content-Type", ""):
                raise ValueError("Le serveur ne renvoie pas une vidéo.")

            with open(temporaire, "wb") as f:
                for bloc in response.iter_content(chunk_size=65536):
                    f.write(bloc)

        temporaire.replace(fichier)

        print(
            f"[{i + 1}/{len(selection_finale)}] "
            f"{mot} : {fichier.name}"
        )

    except (requests.RequestException, OSError, ValueError) as e:

        temporaire.unlink(missing_ok=True)
        print(f"Erreur : {identifiant} : {e}")

print("\nTéléchargement terminé.")