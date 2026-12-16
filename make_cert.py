"""Phase 11 — self-signed HTTPS certificate for the phone page.

Browsers only allow microphone access (Web Speech API) on secure
origins: https:// or localhost. The phone reaches Salvino at
http://<PC-IP>:8000, so the mic is blocked there. A self-signed
cert fixes it: uvicorn serves https, the phone shows a one-time
"not private" warning (expected — it is YOUR cert on YOUR LAN),
you accept it, and the mic unlocks.

Usage (Windows / PowerShell)::

    pip install cryptography        # or use the openssl fallback
    python make_cert.py --host 192.168.1.145
    uvicorn server:app --host 0.0.0.0 --port 8000 ^
        --ssl-keyfile certs/key.pem --ssl-certfile certs/cert.pem

Then open https://192.168.1.145:8000 on the phone (note https —
the token will be asked once more, because https is a new origin
for localStorage). certs/ is gitignored: never commit a private
key, even a self-signed LAN one.
"""

from __future__ import annotations

import argparse
import ipaddress
import os
import sys
from pathlib import Path

DEFAULT_OUT_DIR = "certs"
DEFAULT_DAYS = 825  # max lifetime browsers accept for leaf certs


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Create a self-signed cert for Salvino's "
                    "phone page (mic needs https).")
    parser.add_argument(
        "--host", action="append", default=[],
        help="PC LAN IP or hostname to include (repeatable), "
             "e.g. --host 192.168.1.145")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR,
                        help="where to write key.pem/cert.pem "
                             f"(default: {DEFAULT_OUT_DIR}/)")
    parser.add_argument("--days", type=int, default=DEFAULT_DAYS,
                        help=f"validity in days (default {DEFAULT_DAYS})")
    parser.add_argument("--force", action="store_true",
                        help="overwrite an existing cert")
    return parser.parse_args(argv)


def san_names(hosts) -> list[str]:
    """Subject-alt-names: localhost + loopback always, plus hosts."""
    names = ["localhost", "127.0.0.1"]
    for host in hosts or []:
        host = host.strip()
        if host and host not in names:
            names.append(host)
    return names


def openssl_instructions(hosts, out_dir=DEFAULT_OUT_DIR,
                         days=DEFAULT_DAYS) -> str:
    """Fallback when `cryptography` is not installed."""
    sans = ",".join(
        (f"IP:{h}" if _is_ip(h) else f"DNS:{h}")
        for h in san_names(hosts))
    return (
        "The `cryptography` package is not installed. Either:\n"
        "  pip install cryptography\n"
        "  python make_cert.py " +
        " ".join(f"--host {h}" for h in hosts or []) + "\n"
        "or, with openssl installed:\n"
        f"  mkdir {out_dir}\n"
        f"  openssl req -x509 -newkey rsa:2048 -nodes "
        f"-keyout {out_dir}/key.pem -out {out_dir}/cert.pem "
        f"-days {days} -subj \"/CN=salvino\" "
        f"-addext \"subjectAltName={sans}\"\n"
        "Then serve https:\n"
        "  uvicorn server:app --host 0.0.0.0 --port 8000 "
        f"--ssl-keyfile {out_dir}/key.pem "
        f"--ssl-certfile {out_dir}/cert.pem")


def _is_ip(value: str) -> bool:
    try:
        ipaddress.ip_address(value)
        return True
    except ValueError:
        return False


def make_cert(hosts, out_dir=DEFAULT_OUT_DIR, days=DEFAULT_DAYS,
              force=False) -> dict:
    """Generate key.pem + cert.pem. Returns paths; raises
    ImportError when cryptography is missing, FileExistsError
    when a cert already exists and force is False."""
    out = Path(out_dir)
    key_path, cert_path = out / "key.pem", out / "cert.pem"
    if (key_path.exists() or cert_path.exists()) and not force:
        raise FileExistsError(
            f"{out}/ already has a cert — pass --force to replace it.")
    from cryptography import x509  # noqa: PLC0415  (optional dep)
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID
    import datetime

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    names = [x509.IPAddress(ipaddress.ip_address(h)) if _is_ip(h)
             else x509.DNSName(h) for h in san_names(hosts)]
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME,
                                            "salvino")])
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (x509.CertificateBuilder()
            .subject_name(subject)
            .issuer_name(subject)
            .public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - datetime.timedelta(days=1))
            .not_valid_after(now + datetime.timedelta(days=days))
            .add_extension(x509.SubjectAlternativeName(names),
                           critical=False)
            .sign(key, hashes.SHA256()))
    out.mkdir(parents=True, exist_ok=True)
    key_path.write_bytes(key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.TraditionalOpenSSL,
        serialization.NoEncryption()))
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    try:
        os.chmod(key_path, 0o600)
    except OSError:
        pass  # Windows ACLs don't map; LAN self-signed key
    return {"key": str(key_path), "cert": str(cert_path),
            "hosts": san_names(hosts)}


def main(argv=None) -> int:
    args = parse_args(argv)
    if not args.host:
        print("Tip: pass your PC's LAN IP so the phone trusts the "
              "name it connects to, e.g. "
              "python make_cert.py --host 192.168.1.145")
    try:
        result = make_cert(args.host, out_dir=args.out_dir,
                           days=args.days, force=args.force)
    except ImportError:
        print(openssl_instructions(args.host, args.out_dir, args.days))
        return 2
    except FileExistsError as exc:
        print(exc)
        return 1
    print(f"Wrote {result['key']} and {result['cert']} "
          f"for: {', '.join(result['hosts'])}")
    print("Serve https (mic unlocks on the phone):")
    print("  uvicorn server:app --host 0.0.0.0 --port 8000 "
          f"--ssl-keyfile {result['key']} "
          f"--ssl-certfile {result['cert']}")
    host = args.host[0] if args.host else "<PC-IP>"
    print(f"Then open https://{host}:8000 on the phone and accept "
          "the one-time self-signed warning. The token is asked "
          "once more (https is a new origin).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
