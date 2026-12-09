FROM node:22-bookworm-slim AS build
WORKDIR /app
COPY mobile/package*.json ./
RUN npm ci --legacy-peer-deps
COPY mobile/ ./
ENV EXPO_PUBLIC_API_BASE_URL=/api/auth EXPO_NO_TELEMETRY=1 CI=1
RUN npx --no-install expo export --platform web

FROM caddy:2-alpine
COPY --from=build /app/dist /srv
COPY deploy/Caddyfile /etc/caddy/Caddyfile
