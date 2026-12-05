import os
from dataclasses import dataclass

@dataclass
class Config:
    client_id: str
    access_token: str
    security_id: str
    exchange_segment: str
    instrument_type: str

    @staticmethod
    def _load_env_files() -> None:
        candidates = [
            os.path.join(os.getcwd(), ".env"),
            os.path.join(os.getcwd(), ".env.local"),
            os.path.join(os.getcwd(), ".env.sample"),
            os.path.join(os.getcwd(), ".env.example"),
        ]
        for path in candidates:
            if not os.path.isfile(path):
                continue
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

    @staticmethod
    def load() -> "Config":
        if not os.getenv("DHAN_CLIENT_ID") or not os.getenv("DHAN_ACCESS_TOKEN"):
            Config._load_env_files()
        cid = os.getenv("DHAN_CLIENT_ID")
        tok = os.getenv("DHAN_ACCESS_TOKEN")
        if not cid or not tok:
            raise RuntimeError("Missing DHAN_CLIENT_ID / DHAN_ACCESS_TOKEN")
        return Config(
            client_id=cid,
            access_token=tok,
            security_id=os.getenv("DHAN_SECURITY_ID", "13"),
            exchange_segment=os.getenv("DHAN_EXCHANGE_SEGMENT", "IDX_I"),
            instrument_type=os.getenv("DHAN_INSTRUMENT_TYPE", "INDEX"),
        )
