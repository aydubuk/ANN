"""Generate the local inventory and reproduce the original five folds."""
import hashlib
import subprocess
import sys
from .ayarlar import MAT, KOK, ENVANTER, BOLME
from .bolme import bolmeler


def hazirla():
    if not (MAT / '1.mat').is_file():
        raise SystemExit(f"Missing 1.mat in {MAT}. See README.md for data setup.")
    if BOLME.exists() and not ENVANTER.exists():
        raise SystemExit('Incomplete local metadata. Move sonuclar/ aside and retry.')
    for module, output, arguments in [
        ('kopya_tara', ENVANTER, [MAT, ENVANTER.parent]),
        ('kat_olustur', BOLME, [BOLME.parent]),
    ]:
        if not output.exists():
            subprocess.run([sys.executable, '-m', 'on_isleme.' + module, *arguments],
                           cwd=KOK, check=True)
    rows = bolmeler()
    if hashlib.sha256(BOLME.read_bytes()).hexdigest() != '285fb7f305a2501770ecb94c23c4c07f39bb71e89eebd375f8f3434f3dd8a6de':
        raise SystemExit('Unexpected fold assignments. Check dataset and package versions.')
    print(f"Verified {len(rows)} slices and {len(set(r['kok'] for r in rows))} patient groups.")


if __name__ == '__main__':
    hazirla()
