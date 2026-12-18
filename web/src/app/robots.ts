import type { MetadataRoute } from "next";
import { SITE_URL } from "@/lib/project";

/**
 * Every crawler is welcome, search engines and AI answer engines alike. The answer engines
 * are also named one by one, as on the owner's other sites, so that a later rule for `*`
 * cannot shut them out by accident: a crawler obeys only the group that names it most
 * specifically (RFC 9309), so any rule added for `*` must be added to these groups too.
 */
const AI_CRAWLERS = [
  "GPTBot",
  "OAI-SearchBot",
  "ChatGPT-User",
  "ClaudeBot",
  "Claude-SearchBot",
  "PerplexityBot",
  "Google-Extended",
  "CCBot",
];

export default function robots(): MetadataRoute.Robots {
  return {
    rules: [
      { userAgent: "*", allow: "/" },
      ...AI_CRAWLERS.map((userAgent) => ({ userAgent, allow: "/" })),
    ],
    sitemap: `${SITE_URL}/sitemap.xml`,
  };
}
