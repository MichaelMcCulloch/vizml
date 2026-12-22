# syntax=registry.semanticallyinvalid.net/michaelmcculloch/shared-cicd-images/dockerfile:1.7
FROM oven/bun:1.4.4 AS build
ARG BUILDKIT_CACHE_MOUNT_NS=vizml-frontend
WORKDIR /app
COPY --link package.json bun.lock ./
COPY --link patches ./patches
RUN --mount=type=cache,id=${BUILDKIT_CACHE_MOUNT_NS}-bun,target=/root/.bun/install/cache,sharing=locked \
    bun install --frozen-lockfile
COPY --link tsconfig.json index.html ./
COPY --link src ./src
COPY --link scripts ./scripts
COPY --link public ./public
COPY --link templates ./templates
RUN bun run build

FROM oven/bun:1.4.4-slim
WORKDIR /app
RUN groupadd --gid 10001 app && \
    useradd --uid 10001 --gid 10001 --no-create-home --shell /usr/sbin/nologin app
ENV NODE_ENV=production HOST=0.0.0.0 PORT=5173
COPY --link --from=build /app/dist ./dist
COPY --link --from=build /app/scripts/server.ts ./scripts/server.ts
COPY --link --from=build /app/index.html ./index.html
COPY --link --from=build /app/src ./src
COPY --link --from=build /app/node_modules ./node_modules
COPY --link --from=build /app/package.json ./package.json
COPY --link LICENSE ./LICENSE
USER 10001:10001
EXPOSE 5173
CMD ["bun", "scripts/server.ts", "--production"]
