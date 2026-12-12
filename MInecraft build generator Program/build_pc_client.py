"""Assemble the PC16 inference client without training data or model weights."""
from pathlib import Path
import zipfile


FILES = (
    "start_pc.bat", "requirements-pc.txt", "generate.py", "model.py", "dataset.py",
    "app/__init__.py", "app/pc_bundle.py", "app/paths.py", "app/constants.py",
    "app/training_memory.py",
)

GUIDE = """Minecraft PC16 für Windows

Dieses Archiv enthält das Programm für die private Nutzung auf der CPU.
Du brauchst zusätzlich Python (empfohlen 3.12) und das Modell dit_pc16.zip.
Das Modell ist experimentell und erzeugt Bauwerke bis 16 × 16 × 16 Blöcke.

1. Entpacke den Ordner Minecraft-PC16 in ein beschreibbares Verzeichnis.
2. Lege dit_pc16.zip aus einer vertrauenswürdigen Quelle neben start_pc.bat.
   Lass die Modell-ZIP geschlossen. Der Starter prüft das Paket vor der Installation.
3. Öffne start_pc.bat. Fehlende Python-Pakete lassen sich beim ersten Start
   mit Internetzugang installieren. Danach funktioniert der Starter offline.
4. Gib eine kurze englische Beschreibung ein, etwa small wooden house.
   Im Unterordner exports liegt danach eine .schem-Datei.

Zum Wiederholen mit festem Seed kannst du im Ordner Minecraft-PC16 die
Kommandozeile verwenden. Falls der Starter eine .venv-pc angelegt hat,
verwende .venv-pc\\Scripts\\python.exe anstelle von python.

python generate.py "small wooden house" --run-dir runs/dit_pc16 --offline --device cpu --seed 42 --output house.schem

Bitte beachte LICENSE.txt. Das Paket enthält keine Minecraft-Texturen.
"""


def build():
    root = Path(__file__).resolve().parent
    target = root / "exports" / "Minecraft-PC16-Windows.zip"
    target.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(target.with_suffix(".tmp"), "w", zipfile.ZIP_DEFLATED) as archive:
        for name in FILES:
            data = (root / name).read_bytes()
            if name.endswith(".bat"):
                data = data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
            archive.writestr("Minecraft-PC16/" + name, data)
        archive.write(root.parent / "LICENSE.txt", "Minecraft-PC16/LICENSE.txt")
        archive.writestr("Minecraft-PC16/START.txt", GUIDE.encode("utf-8-sig"))
    target.with_suffix(".tmp").replace(target)
    return target


if __name__ == "__main__":
    print(build())
