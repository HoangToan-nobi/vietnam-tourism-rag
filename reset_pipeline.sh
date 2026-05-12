#!/bin/bash

echo "RESET RAW DATA"
rm -rf data/raw/provinces/*
rm -rf data/raw/attractions/*
rm -rf data/raw/cuisine/*
rm -rf data/raw/historical_sites/*
rm -rf data/raw/culture_festivals/*
rm -rf data/raw/accommodations/*
rm -rf data/raw/travel_guides/*

echo "RESET DOCUMENTS"
rm -rf data/processed/documents/*

echo "RESET CHUNKS"
rm -rf data/processed/chunks/*

echo "RESET METADATA"
rm -rf data/processed/metadata/*

echo "RESET VECTOR STORE"
rm -rf vector_store/*

echo "DONE"
