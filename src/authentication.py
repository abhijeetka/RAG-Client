import requests
import os
import src.state.utils as utils
from authlib.jose import jwt, JsonWebKey
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi import HTTPException, Depends, Request


def get_public_keys(tenant, host):
    resp = requests.get(utils.JWKS_URL.format(tenant=tenant, host=host))
    resp.raise_for_status()
    return JsonWebKey.import_key_set(resp.json())


keycloak_public_keys = {}

security = HTTPBearer()


async def verify_token(request: Request, credentials: HTTPAuthorizationCredentials = Depends(security)):
    token = credentials.credentials
    tenant = request.headers.get("X-TenantId")
    host = os.getenv("HOST")
    print(f"Received Request for tenant: {tenant}, host: {host}")
    try:
        claims = jwt.decode(token, get_public_keys(tenant, host))
        claims.validate()
        return claims
    except Exception as e:
        print("Token verification failed:", e)
        raise HTTPException(status_code=401, detail=f"Invalid token: {str(e)}")