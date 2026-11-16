import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // Static export for the single-container demo (build with NEXT_STATIC_EXPORT=1; FastAPI then serves frontend/out)
  ...(process.env.NEXT_STATIC_EXPORT ? { output: "export" as const, trailingSlash: true } : {}),
};

export default nextConfig;
