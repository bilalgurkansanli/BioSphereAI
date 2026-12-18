import type { MetadataRoute } from "next";
import { SHOTS } from "@/components/site/copy";
import { SITE_UPDATED, SITE_URL } from "@/lib/project";

/**
 * The public pages: the landing page and the guide. Nothing else is listed — on the public
 * build every dashboard, capture and embed route redirects to the guide (next.config.ts).
 *
 * Both languages live at the same address (the language switch is remembered in the browser,
 * Turkish first), so there are no per-language URLs and no hreflang alternates to list.
 */
export default function sitemap(): MetadataRoute.Sitemap {
  return [
    {
      url: SITE_URL,
      lastModified: SITE_UPDATED,
      changeFrequency: "monthly",
      priority: 1,
      images: SHOTS.map((shot) => `${SITE_URL}${shot.src}`),
    },
    {
      url: `${SITE_URL}/rehber`,
      lastModified: SITE_UPDATED,
      changeFrequency: "monthly",
      priority: 0.8,
    },
  ];
}
