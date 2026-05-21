import asyncio
import subprocess
import time
import os
import sys
from playwright.async_api import async_playwright

async def main():
    # Make sure assets dir exists
    os.makedirs("assets", exist_ok=True)
    
    print("Starting Streamlit app...")
    process = subprocess.Popen([sys.executable, "-m", "streamlit", "run", "streamlit_app/mock_app.py", "--server.headless", "true"])
    
    try:
        # Give Streamlit some time to start up
        time.sleep(5)
        
        print("Starting Playwright...")
        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=True)
            context = await browser.new_context(viewport={"width": 1280, "height": 800})
            page = await context.new_page()
            
            # Scenario 1: Basic RAG
            print("Running Scenario 1: Basic RAG...")
            await page.goto("http://localhost:8501")
            await page.wait_for_selector("text=RegulatoryRAG — RBI / SEBI / IRDAI Q&A")
            
            # Select Gemini to avoid rate limits
            await page.click("div[data-baseweb='select']")
            await page.click("li:has-text('google:gemini-3.1-flash-lite-preview')")
            await page.wait_for_timeout(1000)
            
            # Fill question
            await page.fill("textarea", "What are the KYC requirements for onboarding a minor?")
            await page.keyboard.press("Tab")
            await page.click("button:has-text('Ask')")
            
            # Wait for response
            await page.wait_for_selector("text=Retrieved passages", timeout=180000)
            # Give it a moment to render completely
            await page.wait_for_timeout(2000)
            await page.screenshot(path="assets/scenario_1_basic_rag.png")
            print("Saved scenario_1_basic_rag.png")
            
            # Scenario 2: Multi-hop Agent
            print("Running Scenario 2: Multi-hop Agent...")
            await page.goto("http://localhost:8501")
            await page.wait_for_selector("text=RegulatoryRAG — RBI / SEBI / IRDAI Q&A")
            
            # Select Gemini
            await page.click("div[data-baseweb='select']")
            await page.click("li:has-text('google:gemini-3.1-flash-lite-preview')")
            await page.wait_for_timeout(1000)
            
            # Check the multi-hop checkbox
            await page.check("text=Multi-hop agent")
            
            # Fill question
            await page.fill("textarea", "Can an NBFC charge prepayment penalty on floating rate loans to individuals?")
            await page.keyboard.press("Tab")
            await page.click("button:has-text('Ask')")
            
            # Wait for response
            await page.wait_for_selector("text=Final answer (multi-hop)", timeout=180000)
            await page.wait_for_timeout(2000)
            
            # Open the sub-questions expander if possible
            try:
                await page.click("text=Sub-questions and answers")
                await page.wait_for_timeout(500)
            except:
                pass
                
            await page.screenshot(path="assets/scenario_2_multi_hop.png")
            print("Saved scenario_2_multi_hop.png")
            
            # Scenario 3: Citation/Passages Expansion
            print("Running Scenario 3: Citations Expansion...")
            await page.goto("http://localhost:8501")
            await page.wait_for_selector("text=RegulatoryRAG — RBI / SEBI / IRDAI Q&A")
            
            # Select Gemini
            await page.click("div[data-baseweb='select']")
            await page.click("li:has-text('google:gemini-3.1-flash-lite-preview')")
            await page.wait_for_timeout(1000)
            
            await page.fill("textarea", "What is the penalty for non-compliance with cyber security guidelines?")
            await page.keyboard.press("Tab")
            await page.click("button:has-text('Ask')")
            
            await page.wait_for_selector("text=Retrieved passages", timeout=180000)
            await page.wait_for_timeout(1000)
            
            # Click the first expander under retrieved passages
            expander = page.locator("div[data-testid='stExpander']").first
            if await expander.count() > 0:
                await expander.click()
                await page.wait_for_timeout(500)
            
            await page.screenshot(path="assets/scenario_3_citations.png", full_page=False)
            print("Saved scenario_3_citations.png")
            
            await browser.close()
            
    finally:
        print("Terminating Streamlit app...")
        process.terminate()
        process.wait()

if __name__ == "__main__":
    asyncio.run(main())
