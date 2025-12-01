from playwright.sync_api import sync_playwright

def verify_dermaid():
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()

        print("Navigating to http://localhost:3000...")
        page.goto("http://localhost:3000")

        # Check title
        print("Checking title...")
        # Note: The page title might be "Create Next App" unless I changed metadata in layout/page.
        # Let's check for the h1 "DermAid"
        page.wait_for_selector("text=DermAid")

        # Check upload section
        print("Checking upload section...")
        page.wait_for_selector("text=Click to upload an image")

        # Take a screenshot of light mode
        print("Taking screenshot of light mode...")
        page.screenshot(path="verification/light_mode.png")

        # Toggle theme
        print("Toggling theme...")
        # Find the button with moon/sun icon. It has aria-label="Toggle theme"
        page.click('button[aria-label="Toggle theme"]')

        # Take a screenshot of dark mode
        print("Taking screenshot of dark mode...")
        page.screenshot(path="verification/dark_mode.png")

        browser.close()
        print("Verification complete.")

if __name__ == "__main__":
    verify_dermaid()
