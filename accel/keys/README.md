Catalog signing key (Ed25519)

1. `python accel/tools/accel_build.py keygen ~/secure/catalog_priv.pem`
   writes the public key to `app/hal/catalog_pub.pem` and `accel/keys/catalog_pub.pem` (commit both).
2. Store the private key content as the GitHub secret `CATALOG_SIGN_KEY`; never commit it.
3. Also set `HF_TOKEN` (write access to `SmailSnail/PowerToolsAccel`).

Without `app/hal/catalog_pub.pem` the app rejects every remote catalog and only uses the built-in snapshot.
