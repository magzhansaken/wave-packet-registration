# Note on the f-VAE rows of E2n (amendment 17.1)

The `fvae` entries of `e2_neural_rows.jsonl(.gz)` and `e2_neural_rows_dam.jsonl(.gz)` come from the f-VAE with the
reconstruction error averaged over the 2300 samples of a record (`surrogates/neural.py`, now `recon="mean"`). With the
KL weight 0.05 the latent space collapsed and the decoder returned nearly the mean training record. They are kept for
reproducibility of the submitted version only. The corrected runs (`recon="sum"`, plain and forced VAE) are in
`e17_fvae2_A.json` and `e17_fvae2_B_{main,dam_D16}.jsonl.gz`; the article reports those.
