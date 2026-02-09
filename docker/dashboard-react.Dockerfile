FROM node:24-slim

WORKDIR /app

# Copy package files
COPY frontend-new/package*.json ./

# Install dependencies
RUN npm install

# Copy source code
COPY frontend-new/ .

EXPOSE 5173

# ENV VITE_API_URL is handled via docker-compose
CMD ["npm", "run", "dev", "--", "--host", "0.0.0.0"]
