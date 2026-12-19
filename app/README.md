# Interface Next.js

Application React / TypeScript, avec App Router Next.js et CSS responsive.

Depuis la racine du projet :

    npm.cmd --prefix app ci
    npm.cmd --prefix app run build
    powershell -NoProfile -ExecutionPolicy Bypass -File scripts/start_services.ps1

Ouvrir http://127.0.0.1:3000. L'API FastAPI et MLflow démarrent avec le même script.

## Fonctionnalités

- Import par glisser-déposer, aperçu, zoom et déplacement.
- Exemples réels du dataset, par catégorie.
- Comparaison des décisions et export du résultat JSON.
- Métriques réelles, graphique comparatif, recherche et tri des catégories.
- Paramètres, seuils, versions et lien vers l'expérience MLflow.
- Navigation responsive et prise en compte du mouvement réduit.
- Charte graphite / bleu, mode clair et sombre mémorisé localement.
- Synthèse des décisions concordantes ou divergentes des deux modèles.

Aucun score, modèle ou résultat n'est simulé. Les données sont fournies par src/api.py. La configuration du modèle et ses seuils sont réutilisés tels qu'enregistrés.

## Développement

Dans un terminal depuis la racine :

    .\.venv\Scripts\python.exe -m uvicorn src.api:app --host 127.0.0.1 --port 8000

Dans un second terminal :

    npm.cmd --prefix app run dev

Le serveur Next.js relaie les routes /api vers VAD_API_URL, par défaut http://127.0.0.1:8000. Cette adresse n'est pas exposée dans le bundle client. Voir .env.example pour la configuration privée.

    npm.cmd --prefix app run typecheck
    npm.cmd --prefix app run build

Le package-lock.json fige les dépendances. Les fonts sont locales au système ; l'interface n'a pas besoin de polices distantes.

## Utilisation des modèles

Choisir Baseline ou Validation synthétique, puis la catégorie connue de l'objet. Les deux modèles sont spécifiques à cette catégorie. Un résultat normal n'exclut pas un défaut. Les scores ne sont pas des probabilités et aucune localisation n'est produite.

Les photos importées passent uniquement par des fichiers temporaires Python et ne sont pas enregistrées dans le dataset ou MLflow.

Le bouton d'analyse est désactivé pendant le traitement. Un changement d'image, de catégorie ou de collection annule la requête active et efface la décision précédente.

## Arrêt

    powershell -NoProfile -ExecutionPolicy Bypass -File scripts/stop_services.ps1

Les journaux sont dans reports/services/web.*.log et api.*.log.
