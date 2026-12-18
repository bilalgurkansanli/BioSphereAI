/**
 * The open-source project, in one place.
 *
 * Every link on the public site that points at the repository, its documents or its licence
 * is built from these constants, so moving the repository is a one-line change here rather
 * than a hunt through the copy.
 */

export const REPO_URL = "https://github.com/bilalgurkansanli/BioSphereAI";

/** Where the project page itself is published. */
export const SITE_URL = "https://biosphere.bilalgurkansanli.com";

/** The site's one-paragraph description: the meta description and the structured data's. */
export const SITE_DESCRIPTION =
  "Telefonla çekilen bir oda videosundan 8K'ya kadar 360° panorama, odaları birbirine bağlayan bir oynatıcı, kat planı ve deneysel bir 3B gezinti. MIT lisanslı, kendi bilgisayarınızda çalışan açık kaynak bir mühendislik projesi.";

/**
 * The owner's personal site, which defines the person and lists this project among their
 * works. The structured data here points at those two nodes by `@id` instead of describing
 * them again, so search engines and AI answer engines join this page to the same person and
 * the same project they already know from www.bilalgurkansanli.com.
 */
export const OWNER_SITE = "https://www.bilalgurkansanli.com";
export const OWNER_PERSON_ID = `${OWNER_SITE}/#person`;
export const PROJECT_WORK_ID = `${OWNER_SITE}/#work-biosphere`;

/**
 * When the public pages last changed, for the sitemap's `lastmod`. Bump it with any change
 * to the landing page or the guide; a date that moves on every build would tell crawlers
 * nothing.
 */
export const SITE_UPDATED = "2026-12-18";

/**
 * Built as the public project page only (`NEXT_PUBLIC_SITE_ONLY=1`): no engine stands behind
 * it, so the dashboard, capture and embed routes redirect to the guide (see next.config.ts)
 * and the site stops linking to them. Unset, the same code is the full local app.
 */
export const SITE_ONLY = process.env.NEXT_PUBLIC_SITE_ONLY === "1";

/** `owner/name`, for the places that print the repository rather than link to it. */
export const REPO_SLUG = REPO_URL.replace(/^https:\/\/github\.com\//, "");

/** The directory `git clone` creates. */
export const REPO_NAME = REPO_SLUG.split("/").pop() ?? "BioSphereAI";

/** The branch the documentation links resolve against. */
export const DEFAULT_BRANCH = "main";

export const LICENSE = "MIT";

export const AUTHOR = {
  handle: "bilalgurkansanli",
  name: "Bilal Gürkan Şanlı",
  url: "https://github.com/bilalgurkansanli",
} as const;

const blob = (path: string) => `${REPO_URL}/blob/${DEFAULT_BRANCH}/${path}`;

export const DOCS = {
  readme: `${REPO_URL}#readme`,
  readmeTr: blob("README.tr.md"),
  architecture: blob("docs/ARCHITECTURE.md"),
  contributing: blob("CONTRIBUTING.md"),
  license: blob("LICENSE"),
  issues: `${REPO_URL}/issues`,
  newIssue: `${REPO_URL}/issues/new`,
  helpWanted: `${REPO_URL}/issues?q=is%3Aissue%20is%3Aopen%20label%3A%22help%20wanted%22`,
  pulls: `${REPO_URL}/pulls`,
  setupScript: blob("scripts/setup.ps1"),
  envExample: blob("engine/.env.example"),
} as const;

/** What `git clone` takes. */
export const CLONE_URL = `${REPO_URL}.git`;
