import time
from dogtail.tree import root
from dogtail.rawinput import keyCombo


def linux_app_controller(app_name: str, action: str, element_name: str = "", text_data: str = "") -> str:
    app_name_lower = app_name.lower()
    app = None
    
    # 1. Connect to the application
    try:
        for node in root.applications():
            if app_name_lower in node.name.lower():
                app = node
                break
        
        if not app:
            return f"Error: Application '{app_name}' is not currently visible to AT-SPI2."
    except Exception as e:
        return f"Error connecting to AT-SPI2 tree: {str(e)}"

    # Helper function to extract names from GTK4 nested elements
    def get_effective_name(node):
        n = node.name or node.text or node.description
        if n and n.strip():
            return n.strip().replace('\n', ' ')
            
        try:
            for child in node.children:
                cn = child.name or child.text or child.description
                if cn and cn.strip():
                    return cn.strip().replace('\n', ' ')
        except Exception:
            pass
            
        return ""

    valid_roles = ['push button', 'toggle button', 'menu item', 'text', 'label', 'check box']

    try:
        # Action: EXPLORE
        if action == "explore":
            visible_elements = []
            
            for child in app.findChildren(lambda x: x.roleName in valid_roles):
                name = get_effective_name(child)
                if name:
                    visible_elements.append(f"[{child.roleName}] {name}")
            
            unique_elements = list(dict.fromkeys(visible_elements))
            if not unique_elements:
                return "The application is visible, but no interactive elements were found."
                
            return "Available UI Elements:\n" + "\n".join(unique_elements)

        # Action: PRESS_KEY
        elif action == "press_key":
            if not text_data:
                return "Error: 'text_data' is required for 'press_key' action."
            
            try:
                app.grabFocus()
                time.sleep(0.5)
            except Exception:
                pass
                
            keyCombo(text_data)
            return f"Successfully pressed shortcut: {text_data}"

        # ---------------------------------------------------------
        # FIND ELEMENT (For click, type, read)
        if not element_name:
            return f"Error: 'element_name' is required for action '{action}'."
            
        def match_element(node):
            if node.roleName not in valid_roles:
                return False
            return get_effective_name(node).lower() == element_name.lower()
            
        element = app.findChild(match_element)
        
        if not element:
            return f"Error: Element '{element_name}' not found. Try using the 'explore' action first."

        # Action: CLICK
        if action == "click":
            click_target = element
            
            if element.roleName in ['label', 'text'] and element.parent:
                if 'button' in element.parent.roleName:
                    click_target = element.parent

            actions_dict = click_target.actions
            action_executed = False
            
            if actions_dict:
                for pref in ['press', 'click', 'activate', 'toggle']:
                    if pref in actions_dict:
                        click_target.doActionNamed(pref)
                        action_executed = True
                        return f"Successfully clicked on '{element_name}' (using logic action: {pref})."
            
            if not action_executed:
                try:
                    click_target.click()
                    return f"Successfully clicked on '{element_name}' (using mouse simulation)."
                except Exception as e:
                    return f"Failed to click '{element_name}' logically or via mouse. Error: {str(e)}"
            
        # Action: TYPE
        elif action == "type":
            if not text_data:
                return "Error: 'text_data' is required for 'type' action."
                
            try:
                editable = element.queryEditableText()
                editable.setTextContents(text_data)
                return f"Successfully typed text into '{element_name}' (using EditableText interface)."
            except Exception:
                try:
                    element.text = text_data
                    return f"Successfully typed text into '{element_name}' (using text property)."
                except Exception:
                    element.click()
                    time.sleep(0.2)
                    element.typeText(text_data)
                    return f"Successfully typed text into '{element_name}' (using keyboard simulation)."
            
        # Action: READ
        elif action == "read":
            text_content = get_effective_name(element)
            if not text_content:
                return f"Element '{element_name}' is empty or does not support reading text."
            return f"Content of '{element_name}': {text_content}"
            
        else:
            return f"Error: Unknown action '{action}'."

    except Exception as e:
        return f"Failed to execute '{action}' on '{app_name}': {str(e)}"

if __name__ == "__main__":
    app_target = "gnome-calculator"
    
    print("--- Starting Long Equation Automation Test ---")
    print("Make sure gnome-calculator is open. Waiting 2 seconds...\n")
    time.sleep(2)
    
    print("Action: Clicking 'C' (Clear)")
    print(linux_app_controller(app_target, "click", "C"))
    time.sleep(0.5)
    
    equation_buttons = ["1", "5", "+", "2", "0", "×", "3", "="]
    
    print("\n--- Typing Equation ---")
    for btn in equation_buttons:
        print(f"Clicking '{btn}'...")
        result = linux_app_controller(app_target, "click", btn)
        print(f"Result: {result}")
        time.sleep(0.2)
        
    print("\n--- Test Complete ---")