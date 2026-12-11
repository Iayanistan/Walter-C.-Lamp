# Walter Sprint Tracker (standalone)

The team's sprint task tracker as its own website: GitHub Pages hosts the page, Firebase handles Google sign-in and the live database. Every open copy updates within a second or two when anyone changes something.

Files:
- `index.html`: the whole app
- `firebase-config.js`: your Firebase web app config (public by design)
- `firestore.rules`: database security rules. Only Google accounts listed in the `allow` collection can read or write.

## One-time setup

1. Go to [console.firebase.google.com](https://console.firebase.google.com) and click **Create a project**. Google Analytics can stay off.
2. **Sign-in:** go to Build → Authentication → Get started → Sign-in method → **Google** → Enable → Save. Then open Settings → Authorized domains and add `iayanistan.github.io`.
3. **Database:** go to Build → Firestore Database → Create database. Choose **production mode** and any US location.
4. **Rules:** in Firestore → Rules, replace the contents with `firestore.rules` from this folder, then click **Publish**.
5. **Make yourself admin:** in Firestore → Data → Start collection, use these values:
   - Collection ID: `allow`
   - Document ID: your Google email in lowercase
   - Field: `admin`, type boolean, value `true`
6. **Web config:** go to Project settings (the gear icon) → Your apps → Web (`</>`), register an app, and copy the `firebaseConfig` values into `firebase-config.js`.
7. **Hosting:** in the GitHub repo, go to Settings → Pages → Build and deployment. Choose **Deploy from a branch**, then **main** and **/docs**, and click Save. The site will be at `https://iayanistan.github.io/Walter-C.-Lamp/`.

## Moving the data over

1. In the Claude version of the tracker, go to Manage sprint and click **Copy all tracker data**.
2. Open the new site and sign in. As admin, you'll see the setup screen. Paste the data there and click **Import**.
3. In Manage sprint → Team, enter each teammate's Google sign-in email and click Save. This adds them to the allowlist. Each person signs in once and picks their name.

## Notes

- Any allowed teammate can edit data, including the allowlist. Only the PM sees the management screens, but that is an interface choice, not a lock.
- The Spark (free) plan covers this team's usage.
- Automatic deadline emails would need a scheduled Cloud Function, which requires the pay-as-you-go Blaze plan. Until then, the app uses in-app alerts and click-to-email buttons.

## Email + password accounts

Anyone can create an account on the sign-in page, but an account sees nothing until both are true:
1. The person clicked the verification link sent to that email (proves they own it).
2. That email is on the team list (Manage sprint → Team).

So the team list is what restricts who gets in. To also stop strangers from creating empty accounts, turn off sign-up in Firebase (Authentication → Settings → User actions → uncheck "Enable create (sign-up)") and create accounts yourself under Authentication → Users → Add user.

## Multiple teams + admin monitoring

One site, one Firebase project, separate team spaces. Each team's data lives under `teams/<team>/` and only that team's members can read or write it. Every change is appended to `activity/`, which only site admins can read (the sidebar tells everyone that changes are logged).

**One-time setup (in this order):**
1. Firebase console → Firestore → Data → **Start collection** `supers` → Document ID = your sign-in email in lowercase → add any field (e.g. `role` = `admin`) → Save. This makes you a site admin; nobody can do this from the app.
2. Reload the site. An **Admin** tab appears. Click **Move into team** to copy the current tracker into its own team space (nothing is deleted; the old copy stays as an admin-only backup).
3. Firestore → Rules → paste `docs/firestore.rules` → **Publish**.

**Adding a team:** Admin → Add a team (team name, PM name, PM email). The PM signs in with that email, picks their name, and adds teammates in Manage sprint → Team. Teammates can only be added to the PM's own team and can't be made admins.

**Monitoring:** Admin → Activity shows the latest 300 changes across all teams, live, filterable by team. Admin → Teams → **Open** lets you view and edit any team's tracker.
