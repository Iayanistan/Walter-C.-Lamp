# Walter Sprint Tracker (standalone)

The team's sprint task tracker as its own website: GitHub Pages hosts the page, Firebase handles Google and Microsoft sign-in and the live database. Every open copy updates within a second or two when anyone changes something.

Files:
- `index.html`: the whole app
- `firebase-config.js`: your Firebase web app config (public by design)
- `firestore.rules`: database security rules. Only Google or Microsoft accounts listed in the `allow` collection can read or write.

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

## Microsoft (school or work) sign-in

1. Go to [portal.azure.com](https://portal.azure.com), signed in with your school/work Microsoft account → **App registrations** → **New registration**.
   - Name: Walter Sprint Tracker
   - Supported account types: **Accounts in this organizational directory only** (single tenant, so only your organization's accounts can sign in)
   - Redirect URI: Web, `https://walter-sprint-tracker.firebaseapp.com/__/auth/handler`
2. On the app's Overview, copy the **Application (client) ID** and **Directory (tenant) ID**. Under **Certificates & secrets** → **New client secret**, copy the secret's **Value** (shown only once).
3. Firebase console → Authentication → Sign-in method → Add new provider → **Microsoft** → Enable, paste the client ID and secret → Save.
4. Because the app is single tenant, set the tenant: in Firebase's Microsoft provider there is no tenant field, so the page's sign-in button must send it. Put the Directory (tenant) ID into `MS_TENANT` in `firebase-config.js`.
5. Publish the updated `firestore.rules` (Firestore → Rules → paste → Publish). Microsoft emails arrive marked "unverified" in Firebase, so the rules trust them only for the Microsoft provider.
6. In Manage sprint → Team, enter each teammate's school/work email and Save.

If teammates see "Need admin approval", your organization blocks user consent for new apps. Ask IT to grant admin consent for the app, or have that person use Google until then.
