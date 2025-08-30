from fastapi import Security, HTTPException
from fastapi.security import HTTPBearer
from jose import jwt
from jose.utils import base64url_decode
import requests
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.hazmat.backends import default_backend

AUTH0_DOMAIN = "dev-xvaajzp0ekn2id0u.us.auth0.com"
API_AUDIENCE = "https://chargeback-api"
ALGORITHMS = ["RS256"]

security = HTTPBearer()


def get_jwks():
    url = f"https://{AUTH0_DOMAIN}/.well-known/jwks.json"
    return requests.get(url).json()


def construct_rsa_key(jwk):
    """Convert JWK n/e to an RSA public key object"""
    n_int = int.from_bytes(base64url_decode(jwk['n'].encode()), 'big')
    e_int = int.from_bytes(base64url_decode(jwk['e'].encode()), 'big')
    public_numbers = rsa.RSAPublicNumbers(e_int, n_int)
    return public_numbers.public_key(default_backend())


def verify_jwt(token=Security(security)):
    try:
        raw_token = token.credentials.strip().replace("\n", "").replace("\r", "")
        print("Received token snippet:", raw_token[:40], "...")  # Debug

        # 1. Get JWKS
        jwks = get_jwks()

        # 2. Decode header
        unverified_header = jwt.get_unverified_header(raw_token)

        # 3. Match key
        rsa_key = None
        for key in jwks["keys"]:
            if key["kid"] == unverified_header["kid"]:
                rsa_key = construct_rsa_key(key)
                break

        if rsa_key is None:
            raise HTTPException(status_code=401, detail="Key not found in JWKS")

        # 4. Validate token
        payload = jwt.decode(
            raw_token,
            rsa_key,
            algorithms=ALGORITHMS,
            audience=API_AUDIENCE,
            issuer=f"https://{AUTH0_DOMAIN}/"
        )
        return payload

    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=401, detail="Token expired")
    except jwt.JWTClaimsError:
        raise HTTPException(status_code=401, detail="Incorrect claims. Check audience and issuer.")
    except Exception as e:
        print("JWT verification error:", str(e))
        raise HTTPException(status_code=401, detail="Invalid token")
