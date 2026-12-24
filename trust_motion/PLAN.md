# Can a learned gate protect the better existing track?

Use only the 311 training walks of the five main sites to form examples. Split each
site into two by parity of the existing session folds. Rebuild the local radio
dictionary, neural position model with direction augmentation and transition graph
from the other half. Do not query with floor labels. Compare with three existing
out-of-sample proxies (session, unseen route, unseen route without radio). Some
upstream estimators share training data. These are training proxies only.

Check the selector by holding out each training site. Use the same frozen weights and
rules in all eight development buildings. Compare against incumbent and full
correction after applying identical floor handling. Do not score starts or use future
measurements. Count missing positions as failures. No locked test labels.
